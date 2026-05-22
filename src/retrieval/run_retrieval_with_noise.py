import os
import multiprocessing as mp
from functools import partial
import json
from tqdm import tqdm
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import argparse
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, util
from openai import OpenAI
from transformers import AutoModel, AutoTokenizer
from sklearn.preprocessing import normalize
from src.retrieval.eval_utils import evaluate_retrieval, evaluate_retrieval_turn2session
from src.retrieval.index_expansion_utils import fetch_expansion_from_cache, resolve_expansion
import random
from datetime import datetime

from src.retrieval.result_entry_utils import has_target_entry, is_abstention_entry


client = OpenAI(
    api_key=os.environ.get("OPENAI_API_KEY", "empty"),
    base_url=os.environ.get("OPENAI_BASE_URL", "http://localhost:8001/v1"),
)


def get_model_path(env_name, default_model_id):
    """Resolve model path from an environment variable, falling back to a HF model id."""
    return os.environ.get(env_name, default_model_id)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--in_file', type=str, required=True)
    parser.add_argument('--out_dir', type=str, required=True)
    parser.add_argument('--outfile_prefix', type=str, default=None, required=False)
    parser.add_argument('--cache_dir')

    # basic parameters
    parser.add_argument('--retriever', type=str, required=True,
                        choices=['oracle', 'flat-bm25', 'flat-contriever', 'flat-stella', 'flat-gte', 'flat-gemma', 'flat-qwen3', 'flat-qwen3-4b', 'flat-qwen3-0.6b', 'flat-nv-embed', 'flat-mxbai', 'flat-mxbai-xsmall', 'flat-gte-qwen1.5', 'flat-bge-large-en', 'flat-llm-embedder', 'flat-e5-large-v2', 'flat-gte-large-en-v1.5'])
    parser.add_argument('--granularity', type=str, required=True, choices=['session', 'turn'])
    parser.add_argument('--use_query_prompt', action='store_true', default=False,
                        help='Use official query prompts for retrieval models (recommended for better performance). Note: e5 models always use prompts regardless of this flag.')

    # Custom query prompt parameters
    parser.add_argument('--query_prompt_file', type=str, default=None,
                        help='Path to custom query prompt JSON file. If not specified but --query_prompt_type is set, uses default path: ../../data/query_prompt.json')
    parser.add_argument('--query_prompt_type', type=str, default=None,
                        choices=['baseline', 'natural', 'declarative', 'Implicit'],
                        help='Type of custom query prompt to use (e.g., baseline, natural, declarative, Implicit). Mutually exclusive with --use_query_prompt.')
    parser.add_argument('--query_prompt_index', type=int, default=0,
                        help='Index of the prompt template to use when the selected type has multiple templates (default: 0)')
    parser.add_argument('--query_prompt_text', type=str, default=None,
                        help='Raw query prompt prefix to prepend before each query. Mutually exclusive with --use_query_prompt and --query_prompt_type.')

    parser.add_argument('--output_mode', type=str, default='full', choices=['full', 'lite'],
                        help='Output log format: full keeps duplicated source text; lite stores compact, non-recoverable fields only.')
    parser.add_argument('--noise_preview_chars', type=int, default=160,
                        help='Number of characters to keep for each noise item preview in lite output.')

    # index expansion
    parser.add_argument('--index_expansion_method', type=str, default='none',
                        choices=['none', 'session-summ', 'session-keyphrase', 'session-userfact', 'turn-keyphrase', 'turn-userfact'])
    parser.add_argument('--index_expansion_llm', type=str, default=None)
    parser.add_argument('--index_expansion_result_cache', type=str, default=None)
    parser.add_argument('--index_expansion_result_join_mode', type=str, default='none',
                        choices=['separate', 'split-separate', 'merge', 'split-merge', 'replace', 'split-replace', 'none'])

    # NOISE INJECTION PARAMETERS
    parser.add_argument('--noise_template_file', type=str, default=None,
                        help='Path to LLM template noise file (e.g., llm_template.json)')
    parser.add_argument('--noise_injection_mode', type=str, default='ratio', choices=['ratio', 'fixed'],
                        help='Injection mode: "ratio" uses noise_ratio as the target noise share in the final corpus, "fixed" injects all templates from selected categories')
    parser.add_argument('--noise_ratio', type=float, default=0.0,
                        help='Target final-corpus noise concentration: |D_noise| / (|D_orig| + |D_noise|). Only used when noise_injection_mode="ratio"')
    parser.add_argument('--noise_categories', type=str, nargs='+', default=None,
                        help='Specific template categories to use (e.g., greeting_ready apology). If None, use all.')
    parser.add_argument('--noise_strategy', type=str, default='random', choices=['random', 'per_session', 'clustered'],
                        help='Strategy for noise placement: random (anywhere), per_session (one per session), clustered (grouped together)')
    parser.add_argument('--noise_seed', type=int, default=42,
                        help='Random seed for reproducibility')

    return parser.parse_args()


def check_args(args):
    print(args)
    if args.index_expansion_method != 'none':
        print('Note: index expansion method {} specified'.format(args.index_expansion_method))
        assert args.index_expansion_result_join_mode is not None and args.index_expansion_result_join_mode != 'none'
        if args.index_expansion_method in ['session-summ', 'session-keyphrase', 'session_userfact']:
            assert args.granularity == 'session'
        if args.index_expansion_result_cache is not None and args.index_expansion_result_cache != None:
            assert args.index_expansion_method in args.index_expansion_result_cache
            print('Using cached index expansion results at', args.index_expansion_result_cache)

    # Check custom query prompt parameters
    supported_retrievers = ['flat-stella', 'flat-gte', 'flat-qwen3', 'flat-qwen3-4b', 'flat-qwen3-0.6b']
    if args.query_prompt_text is not None:
        if args.use_query_prompt or args.query_prompt_type is not None:
            raise ValueError("--query_prompt_text is mutually exclusive with --use_query_prompt and --query_prompt_type.")
        if args.retriever not in supported_retrievers:
            print(f"Warning: Custom query prompts are only supported for {supported_retrievers}. Current retriever: {args.retriever}")
        print(f'Custom query prompt enabled via raw text ({len(args.query_prompt_text)} chars)')

    if args.query_prompt_type is not None:
        # Mutually exclusive with --use_query_prompt
        if args.use_query_prompt:
            raise ValueError("--use_query_prompt and --query_prompt_type are mutually exclusive. Please use only one.")
        if args.query_prompt_text is not None:
            raise ValueError("--query_prompt_type and --query_prompt_text are mutually exclusive. Please use only one.")

        # Set default prompt file path if not specified
        if args.query_prompt_file is None:
            script_dir = os.path.dirname(os.path.abspath(__file__))
            args.query_prompt_file = os.path.join(script_dir, '../../data/query_prompt.json')

        # Check prompt file exists
        assert os.path.exists(args.query_prompt_file), f"Query prompt file not found: {args.query_prompt_file}"

        # Check retriever supports custom prompts
        if args.retriever not in supported_retrievers:
            print(f"Warning: Custom query prompts are only supported for {supported_retrievers}. Current retriever: {args.retriever}")

        print(f'Custom query prompt enabled: type={args.query_prompt_type}, index={args.query_prompt_index}, file={args.query_prompt_file}')

    if args.noise_preview_chars <= 0:
        raise ValueError('--noise_preview_chars must be greater than 0.')

    # Check noise parameters
    if args.noise_template_file is not None:
        assert os.path.exists(args.noise_template_file), f"Noise template file not found: {args.noise_template_file}"
        if args.noise_injection_mode == 'ratio':
            assert args.noise_ratio > 0, "noise_ratio must be greater than 0 when using noise_injection_mode='ratio'"
            print(f'Noise injection enabled: mode={args.noise_injection_mode}, ratio={args.noise_ratio}, strategy={args.noise_strategy}, seed={args.noise_seed}')
        else:  # fixed mode
            print(f'Noise injection enabled: mode={args.noise_injection_mode} (inject all templates), strategy={args.noise_strategy}, seed={args.noise_seed}')
        if args.noise_categories:
            print(f'Using specific noise categories: {args.noise_categories}')
        else:
            print('Using all available noise categories')


def load_query_prompts(prompt_file):
    """Load query prompt templates from JSON file"""
    with open(prompt_file, 'r', encoding='utf-8') as f:
        return json.load(f)


def get_custom_query_prompt(args):
    """Get custom query prompt based on arguments"""
    if args.query_prompt_text is not None:
        return args.query_prompt_text

    if args.query_prompt_type is None:
        return None

    prompts = load_query_prompts(args.query_prompt_file)

    if args.query_prompt_type not in prompts:
        raise ValueError(f"Query prompt type '{args.query_prompt_type}' not found in {args.query_prompt_file}")

    type_prompts = prompts[args.query_prompt_type]

    if args.query_prompt_index < 0 or args.query_prompt_index >= len(type_prompts):
        raise ValueError(f"Prompt index {args.query_prompt_index} out of range for type '{args.query_prompt_type}' (has {len(type_prompts)} templates)")

    return type_prompts[args.query_prompt_index]


def build_ranked_item(corpus_id, text, timestamp, output_mode='full', noise_preview_chars=160):
    item = {
        'corpus_id': corpus_id,
        'timestamp': timestamp,
        'is_noise': corpus_id.startswith('NOISE_')
    }
    if output_mode == 'full':
        item['text'] = text
    elif item['is_noise'] and text:
        item['noise_text_preview'] = text[:noise_preview_chars]
    return item


def build_result_entry(entry, query, ranked_items, original_corpus_size, noise_templates, args):
    result = {
        'question_id': entry['question_id'],
        'question_type': entry['question_type'],
        'question': entry['question'],
        'answer': entry['answer'],
        'answer_session_ids': entry['answer_session_ids'],
        'is_abstention': is_abstention_entry(entry),
        'has_target': has_target_entry(entry),
        'retrieval_results': {
            'query': query,
            'ranked_items': ranked_items,
            'metrics': {
                'session': {},
                'turn': {}
            },
            'noise_statistics': {
                'original_corpus_size': original_corpus_size,
                'total_corpus_size': len(ranked_items),
                'num_noise_injected': len(ranked_items) - original_corpus_size,
                'target_noise_ratio': args.noise_ratio if noise_templates else 0.0,
                'realized_noise_ratio': ((len(ranked_items) - original_corpus_size) / len(ranked_items)) if noise_templates and ranked_items else 0.0,
                'noise_ratio_definition': '|D_noise| / (|D_orig| + |D_noise|)',
                'noise_strategy': args.noise_strategy if noise_templates else 'none'
            }
        }
    }

    if args.output_mode == 'full':
        result.update({
            'question_date': entry['question_date'],
            'haystack_dates': entry['haystack_dates'],
            'haystack_sessions': entry['haystack_sessions'],
            'haystack_session_ids': entry['haystack_session_ids'],
        })

    return result


def build_run_metadata(args, out_file, custom_query_prompt, noise_templates, in_data, results, averaged_results, ignored_qs_abstention, ignored_qs_no_target):
    effective_sample_count = len(results) - len(ignored_qs_abstention) - len(ignored_qs_no_target)
    query_prompt_source = 'none'
    if args.query_prompt_text is not None:
        query_prompt_source = 'raw_text'
    elif args.query_prompt_type is not None:
        query_prompt_source = 'prompt_file'
    elif args.use_query_prompt:
        query_prompt_source = 'official'

    if args.output_mode == 'lite':
        output_fields = [
            'question_id', 'question_type', 'question', 'answer', 'answer_session_ids',
            'is_abstention', 'has_target', 'retrieval_results.query',
            'retrieval_results.ranked_items[*].corpus_id',
            'retrieval_results.ranked_items[*].timestamp',
            'retrieval_results.ranked_items[*].is_noise',
            'retrieval_results.ranked_items[*].noise_text_preview (noise only)',
            'retrieval_results.metrics', 'retrieval_results.noise_statistics'
        ]
    else:
        output_fields = ['full retrieval log format (including haystack sessions and ranked item text)']

    return {
        'log_format_version': 1,
        'created_at': datetime.now().isoformat(timespec='seconds'),
        'results_file': out_file,
        'output_mode': args.output_mode,
        'noise_preview_chars': args.noise_preview_chars if args.output_mode == 'lite' else None,
        'in_file': args.in_file,
        'retriever': args.retriever,
        'granularity': args.granularity,
        'use_query_prompt': args.use_query_prompt,
        'query_prompt_source': query_prompt_source,
        'query_prompt_file': args.query_prompt_file,
        'query_prompt_type': args.query_prompt_type,
        'query_prompt_index': args.query_prompt_index if args.query_prompt_type is not None else None,
        'query_prompt_text': custom_query_prompt,
        'noise_template_file': args.noise_template_file,
        'noise_injection_mode': args.noise_injection_mode if noise_templates else 'none',
        'noise_ratio': args.noise_ratio if noise_templates else 0.0,
        'noise_ratio_definition': '|D_noise| / (|D_orig| + |D_noise|)',
        'noise_categories': args.noise_categories,
        'noise_strategy': args.noise_strategy if noise_templates else 'none',
        'noise_seed': args.noise_seed if noise_templates else None,
        'selected_noise_template_count': len(noise_templates) if noise_templates else 0,
        'num_input_questions': len(in_data),
        'num_logged_questions': len(results),
        'num_abstention_questions': len(ignored_qs_abstention),
        'num_no_target_questions': len(ignored_qs_no_target),
        'num_effective_questions': effective_sample_count,
        'averaged_results': averaged_results,
        'output_fields': output_fields,
    }


def load_noise_templates(noise_file, noise_categories=None):
    """Load LLM template noise from JSON file"""
    with open(noise_file, 'r', encoding='utf-8') as f:
        all_templates = json.load(f)

    if noise_categories is None:
        # Use all categories
        selected_templates = []
        for category, templates in all_templates.items():
            selected_templates.extend(templates)
    else:
        # Use only specified categories
        selected_templates = []
        for category in noise_categories:
            if category in all_templates:
                selected_templates.extend(all_templates[category])
            else:
                print(f"Warning: category '{category}' not found in noise template file")

    return selected_templates


def calculate_noise_count(original_corpus_size, noise_ratio):
    """Choose |D_noise| so noise_ratio approximates |D_noise| / (|D_orig| + |D_noise|)."""
    if noise_ratio <= 0:
        return 0
    if noise_ratio >= 1:
        raise ValueError("noise_ratio must be in [0, 1) for ratio-mode injection")
    return max(1, int(round((noise_ratio * original_corpus_size) / (1.0 - noise_ratio))))


def inject_noise_into_corpus(corpus, corpus_ids, corpus_timestamps, noise_templates,
                              noise_ratio, noise_injection_mode, noise_strategy, entry_id, seed):
    """
    Inject noise templates into the corpus

    Args:
        corpus: List of document texts
        corpus_ids: List of document IDs
        corpus_timestamps: List of timestamps
        noise_templates: List of template strings to inject
        noise_ratio: Target final-corpus noise concentration:
            |D_noise| / (|D_orig| + |D_noise|), only used when noise_injection_mode='ratio'
        noise_injection_mode: 'ratio' (use noise_ratio) or 'fixed' (inject all templates)
        noise_strategy: 'random', 'per_session', or 'clustered'
        entry_id: Identifier for current entry (for generating unique noise IDs)
        seed: Random seed

    Returns:
        Modified corpus, corpus_ids, corpus_timestamps
    """
    if not noise_templates:
        return corpus, corpus_ids, corpus_timestamps

    # Set random seed for reproducibility
    rng = random.Random(seed + hash(entry_id) % 1000)

    # Calculate number of noise items to inject
    if noise_injection_mode == 'fixed':
        # Fixed mode: inject ALL templates from selected categories
        n_noise = len(noise_templates)
        noise_samples = noise_templates  # Use all templates
    else:
        # Ratio mode: choose |D_noise| to approximate the final-corpus concentration.
        if noise_ratio <= 0:
            return corpus, corpus_ids, corpus_timestamps
        n_noise = calculate_noise_count(len(corpus), noise_ratio)

        # Sample noise templates
        if n_noise > len(noise_templates):
            # Sample with replacement if we need more noise than available templates
            noise_samples = rng.choices(noise_templates, k=n_noise)
        else:
            noise_samples = rng.sample(noise_templates, k=n_noise)

    # Create noise entries
    noise_corpus = []
    noise_ids = []
    noise_timestamps = []

    for i, template in enumerate(noise_samples):
        noise_corpus.append(template)
        noise_ids.append(f"NOISE_{entry_id}_{i}")
        # Use a dummy timestamp (could also randomly sample from existing timestamps)
        noise_timestamps.append("noise")

    # Apply injection strategy
    if noise_strategy == 'random':
        # Randomly interleave noise throughout corpus
        combined = list(zip(corpus, corpus_ids, corpus_timestamps))
        noise_combined = list(zip(noise_corpus, noise_ids, noise_timestamps))

        # Generate random positions
        positions = sorted(rng.sample(range(len(combined) + n_noise), n_noise))

        # Insert noise at random positions
        for pos, noise_item in zip(positions, noise_combined):
            combined.insert(pos, noise_item)

        corpus, corpus_ids, corpus_timestamps = zip(*combined)
        corpus, corpus_ids, corpus_timestamps = list(corpus), list(corpus_ids), list(corpus_timestamps)

    elif noise_strategy == 'per_session':
        # Distribute noise evenly across sessions (approximately one per session)
        # This requires knowing session boundaries, which we can infer from IDs
        session_boundaries = []
        current_session = None
        for i, doc_id in enumerate(corpus_ids):
            session_id = doc_id.split('_')[0]
            if session_id != current_session:
                session_boundaries.append(i)
                current_session = session_id
        session_boundaries.append(len(corpus))

        # Inject one noise item per session
        combined = list(zip(corpus, corpus_ids, corpus_timestamps))
        noise_idx = 0
        offset = 0
        for i in range(len(session_boundaries) - 1):
            if noise_idx >= len(noise_samples):
                break
            # Insert at random position within this session
            session_start = session_boundaries[i] + offset
            session_end = session_boundaries[i + 1] + offset
            insert_pos = rng.randint(session_start, session_end)
            combined.insert(insert_pos, (noise_corpus[noise_idx], noise_ids[noise_idx], noise_timestamps[noise_idx]))
            noise_idx += 1
            offset += 1

        corpus, corpus_ids, corpus_timestamps = zip(*combined)
        corpus, corpus_ids, corpus_timestamps = list(corpus), list(corpus_ids), list(corpus_timestamps)

    elif noise_strategy == 'clustered':
        # Add all noise at the beginning as a cluster
        corpus = noise_corpus + corpus
        corpus_ids = noise_ids + corpus_ids
        corpus_timestamps = noise_timestamps + corpus_timestamps

    else:
        raise ValueError(f"Unknown noise strategy: {noise_strategy}")

    return corpus, corpus_ids, corpus_timestamps


def get_outfile_prefix(args):
    if args.outfile_prefix is not None and args.outfile_prefix.lower() != 'none':
        outfile_prefix = args.outfile_prefix
    else:
        outfile_prefix = args.in_file.split('/')[-1]
    return outfile_prefix


class DenseRetrievalMaster:
    def __init__(self, args, gpu_id, custom_query_prompt=None):
        self.args = args
        self.device = torch.device('cuda', gpu_id)
        self.custom_query_prompt = custom_query_prompt
        self.prepare_retriever()

    def prepare_retriever(self):
        self.retriever_model = None

        if self.args.retriever == 'flat-contriever':
            model_path = get_model_path("CONTRIEVER_MODEL", "facebook/contriever")
            model = AutoModel.from_pretrained(model_path).to(self.device)
            tokenizer = AutoTokenizer.from_pretrained(model_path)
            self.retriever_model = (tokenizer, model)

        elif self.args.retriever == 'flat-stella':
            # 使用官方推荐的 SentenceTransformer 加载方式
            model_dir = get_model_path("STELLA_MODEL", "NovaSearch/stella_en_1.5B_v5")
            model = SentenceTransformer(model_dir, trust_remote_code=True, device=self.device)
            self.retriever_model = model

        elif self.args.retriever == 'flat-gte':
            # 使用官方推荐的 SentenceTransformer 加载方式
            model_path = get_model_path("GTE_QWEN2_7B_MODEL", "Alibaba-NLP/gte-Qwen2-7B-instruct")
            model = SentenceTransformer(model_path, trust_remote_code=True, device=self.device)
            model.max_seq_length = 8192  # GTE 支持长序列
            self.retriever_model = model

        elif self.args.retriever == 'flat-gemma':
            # 使用官方推荐的 SentenceTransformer 加载方式
            model_path = get_model_path("GEMMA_EMBEDDING_MODEL", "google/embeddinggemma-300m")
            model = SentenceTransformer(model_path, trust_remote_code=True, device=self.device)
            self.retriever_model = model

        elif self.args.retriever == 'flat-qwen3':
            # 使用官方推荐的 SentenceTransformer 加载方式
            # 推荐启用 flash_attention_2 以提高速度和节省内存，并设置 padding_side 为 "left"
            model_path = get_model_path("QWEN3_EMBEDDING_8B_MODEL", "Qwen/Qwen3-Embedding-8B")
            # try:
            #     # 尝试使用 flash_attention_2 优化
            #     model = SentenceTransformer(
            #         model_path,
            #         trust_remote_code=True,
            #         model_kwargs={"attn_implementation": "flash_attention_2", "device_map": "auto"},
            #         tokenizer_kwargs={"padding_side": "left"}
            #     )
            # except:
            #     # 如果 flash_attention_2 不可用，使用基础配置
            #     print("Warning: flash_attention_2 not available, using default attention")
            #     model = SentenceTransformer(model_path, trust_remote_code=True, device=self.device)
            model = SentenceTransformer(model_path, trust_remote_code=True, device=self.device)
            model.max_seq_length = 8192
            self.retriever_model = model

        elif self.args.retriever == 'flat-qwen3-4b':
            # 使用官方推荐的 SentenceTransformer 加载方式（与 8B 相同）
            # 推荐启用 flash_attention_2 以提高速度和节省内存，并设置 padding_side 为 "left"
            model_path = get_model_path("QWEN3_EMBEDDING_4B_MODEL", "Qwen/Qwen3-Embedding-4B")
            # try:
            #     # 尝试使用 flash_attention_2 优化
            #     model = SentenceTransformer(
            #         model_path,
            #         trust_remote_code=True,
            #         model_kwargs={"attn_implementation": "flash_attention_2", "device_map": "auto"},
            #         tokenizer_kwargs={"padding_side": "left"}
            #     )
            # except:
            #     # 如果 flash_attention_2 不可用，使用基础配置
            #     print("Warning: flash_attention_2 not available, using default attention")
            #     model = SentenceTransformer(model_path, trust_remote_code=True, device=self.device)
            model = SentenceTransformer(model_path, trust_remote_code=True, device=self.device)
            model.max_seq_length = 8192
            self.retriever_model = model

        elif self.args.retriever == 'flat-qwen3-0.6b':
            # Qwen3-Embedding-0.6B 配置（与 4B/8B 相同的加载方式）
            model_path = get_model_path("QWEN3_EMBEDDING_0_6B_MODEL", "Qwen/Qwen3-Embedding-0.6B")
            model = SentenceTransformer(model_path, trust_remote_code=True, device=self.device)
            model.max_seq_length = 8192
            self.retriever_model = model

        elif self.args.retriever == 'flat-nv-embed':
            # 使用官方推荐的 SentenceTransformer 加载方式
            # NV-Embed-v2 特殊配置：max_seq_length=32768, padding_side="right"
            model_path = get_model_path("NV_EMBED_MODEL", "nvidia/NV-Embed-v2")
            model = SentenceTransformer(model_path, trust_remote_code=True, device=self.device)
            # model.max_seq_length = 32768  # NV-Embed-v2 支持超长序列
            model.max_seq_length = 8192
            model.tokenizer.padding_side = "right"  # 官方推荐右侧填充
            self.retriever_model = model

        elif self.args.retriever == 'flat-mxbai':
            # mxbai-embed-large-v1 配置
            model_path = get_model_path("MXBAI_LARGE_MODEL", "mixedbread-ai/mxbai-embed-large-v1")
            # 使用 truncate_dim=512 以获得更好的性能
            model = SentenceTransformer(model_path, trust_remote_code=True, device=self.device, truncate_dim=512)
            self.retriever_model = model

        elif self.args.retriever == 'flat-mxbai-xsmall':
            # mxbai-embed-xsmall-v1 配置
            # 原始维度: 384, 最大序列长度: 512
            model_path = get_model_path("MXBAI_XSMALL_MODEL", "mixedbread-ai/mxbai-embed-xsmall-v1")
            model = SentenceTransformer(model_path, trust_remote_code=True, device=self.device)
            self.retriever_model = model

        elif self.args.retriever == 'flat-gte-qwen1.5':
            # gte-Qwen1.5-7B-instruct 配置
            # 原始维度: 4096, 最大序列长度: 32768
            model_path = get_model_path("GTE_QWEN1_5_7B_MODEL", "iic/gte_Qwen1.5-7B-instruct")
            model = SentenceTransformer(model_path, trust_remote_code=True, device=self.device)
            model.max_seq_length = 8192  # 设置为8192以平衡性能和内存
            self.retriever_model = model

        elif self.args.retriever == 'flat-bge-large-en':
            # bge-large-en-v1.5 配置
            # 原始维度: 1024, 最大序列长度: 512
            model_path = get_model_path("BGE_LARGE_EN_MODEL", "BAAI/bge-large-en-v1.5")
            model = SentenceTransformer(model_path, trust_remote_code=True, device=self.device)
            self.retriever_model = model

        elif self.args.retriever == 'flat-llm-embedder':
            # llm-embedder 配置
            # 原始维度: 768, 最大序列长度: 512
            model_path = get_model_path("LLM_EMBEDDER_MODEL", "BAAI/llm-embedder")
            model = SentenceTransformer(model_path, trust_remote_code=True, device=self.device)
            self.retriever_model = model

        elif self.args.retriever == 'flat-e5-large-v2':
            # e5-large-v2 配置
            # 原始维度: 1024, 最大序列长度: 512
            model_path = get_model_path("E5_LARGE_V2_MODEL", "intfloat/e5-large-v2")
            model = SentenceTransformer(model_path, trust_remote_code=True, device=self.device)
            self.retriever_model = model

        elif self.args.retriever == 'flat-gte-large-en-v1.5':
            # gte-large-en-v1.5 配置
            # 原始维度: 1024, 最大序列长度: 8192
            model_path = get_model_path("GTE_LARGE_EN_MODEL", "Alibaba-NLP/gte-large-en-v1.5")
            model = SentenceTransformer(model_path, trust_remote_code=True, device=self.device)
            self.retriever_model = model

    def run_flat_retrieval(self, query, retriever, corpus):
        if retriever == 'flat-bm25':
            tokenized_corpus = [doc.split(" ") for doc in corpus]
            bm25 = BM25Okapi(tokenized_corpus)
            scores = bm25.get_scores(query.split(" "))
            return np.argsort(scores)[::-1]

        elif retriever in ['flat-contriever', 'flat-stella', 'flat-gte', 'flat-gemma', 'flat-qwen3', 'flat-qwen3-4b', 'flat-qwen3-0.6b', 'flat-nv-embed', 'flat-mxbai', 'flat-mxbai-xsmall', 'flat-gte-qwen1.5', 'flat-bge-large-en', 'flat-llm-embedder', 'flat-e5-large-v2', 'flat-gte-large-en-v1.5']:
            model2bsz = {'flat-contriever': 128, 'flat-stella': 64, 'flat-gte': 1, 'flat-gemma': 32, 'flat-qwen3': 1, 'flat-qwen3-4b': 1, 'flat-qwen3-0.6b': 8, 'flat-nv-embed': 8, 'flat-mxbai': 32, 'flat-mxbai-xsmall': 64, 'flat-gte-qwen1.5': 1, 'flat-bge-large-en': 64, 'flat-llm-embedder': 64, 'flat-e5-large-v2': 64, 'flat-gte-large-en-v1.5': 64}
            bsz = model2bsz[retriever]

            if retriever == 'flat-contriever':
                tokenizer, model = self.retriever_model
                def mean_pooling(token_embeddings, mask):
                    token_embeddings = token_embeddings.masked_fill(~mask[..., None].bool(), 0.)
                    sentence_embeddings = token_embeddings.sum(dim=1) / mask.sum(dim=1)[..., None]
                    return sentence_embeddings

                with torch.no_grad():
                    inputs = tokenizer([query], padding=True, truncation=True, return_tensors='pt')
                    inputs = {k: v.to(model.device) for k, v in inputs.items()}
                    outputs = model(**inputs)
                    query_vectors = mean_pooling(outputs[0], inputs['attention_mask']).detach().cpu()
                    all_docs_vectors = []
                    dataloader = DataLoader(corpus, batch_size=bsz, shuffle=False)
                    for batch in dataloader:
                        inputs = tokenizer(batch, padding=True, truncation=True, return_tensors='pt')
                        inputs = {k: v.to(model.device) for k, v in inputs.items()}
                        outputs = model(**inputs)
                        cur_docs_vectors = mean_pooling(outputs[0], inputs['attention_mask']).detach().cpu()
                        all_docs_vectors.append(cur_docs_vectors)
                    all_docs_vectors = np.concatenate(all_docs_vectors, axis=0)
                    scores = (query_vectors @ all_docs_vectors.T).squeeze()

            elif retriever == 'flat-stella':
                # 使用官方推荐的 SentenceTransformer 编码方式
                model = self.retriever_model
                query_prompt_name = "s2p_query"  # 检索任务专用 prompt

                with torch.no_grad():
                    # 编码 query（优先使用自定义 prompt，其次使用官方 prompt）
                    if self.custom_query_prompt is not None:
                        q_emb = model.encode([query], normalize_embeddings=True, prompt=self.custom_query_prompt)
                    elif self.args.use_query_prompt:
                        q_emb = model.encode([query], normalize_embeddings=True, prompt_name=query_prompt_name)
                    else:
                        q_emb = model.encode([query], normalize_embeddings=True)

                    # 编码 corpus（批量处理）
                    doc_embs = model.encode(corpus, normalize_embeddings=True, batch_size=bsz)

                    # 计算相似度得分
                    scores = (q_emb @ doc_embs.T).squeeze(0)
                    scores = torch.from_numpy(scores)

            elif retriever == 'flat-gte':
                # 使用官方推荐的 SentenceTransformer 编码方式
                model = self.retriever_model
                query_prompt_name = "query"  # GTE 的查询 prompt

                with torch.no_grad():
                    # 编码 query（优先使用自定义 prompt，其次使用官方 prompt）
                    if self.custom_query_prompt is not None:
                        q_emb = model.encode([query], normalize_embeddings=True, prompt=self.custom_query_prompt)
                    elif self.args.use_query_prompt:
                        q_emb = model.encode([query], normalize_embeddings=True, prompt_name=query_prompt_name)
                    else:
                        q_emb = model.encode([query], normalize_embeddings=True)

                    # 编码 corpus（批量处理，不使用 prompt）
                    doc_embs = model.encode(corpus, normalize_embeddings=True, batch_size=bsz)

                    # 计算相似度得分
                    scores = (q_emb @ doc_embs.T).squeeze(0)
                    scores = torch.from_numpy(scores)

            elif retriever == 'flat-gemma':
                # 使用官方推荐的 encode_query 和 encode_document 方法
                model = self.retriever_model

                with torch.no_grad():
                    # 编码 query（使用 encode_query）
                    q_emb = model.encode_query(query)

                    # 编码 corpus（使用 encode_document，批量处理）
                    doc_embs = model.encode_document(corpus, batch_size=bsz)

                    # 计算相似度得分（使用模型自带的 similarity 方法）
                    # similarity 方法期望输入形状为 (1, dim) 和 (n, dim)
                    if len(q_emb.shape) == 1:
                        q_emb = q_emb.reshape(1, -1)
                    scores = model.similarity(q_emb, doc_embs).squeeze(0)

                    # 确保是 torch tensor
                    if not isinstance(scores, torch.Tensor):
                        scores = torch.from_numpy(scores) if isinstance(scores, np.ndarray) else torch.tensor(scores)

            elif retriever == 'flat-qwen3':
                # 使用官方推荐的 SentenceTransformer 编码方式
                # Query 使用 prompt_name="query"，Document 不使用 prompt
                model = self.retriever_model

                with torch.no_grad():
                    # 编码 query（优先使用自定义 prompt，其次使用官方 prompt）
                    if self.custom_query_prompt is not None:
                        q_emb = model.encode([query], prompt=self.custom_query_prompt, normalize_embeddings=True)
                    elif self.args.use_query_prompt:
                        q_emb = model.encode([query], prompt_name="query", normalize_embeddings=True)
                    else:
                        q_emb = model.encode([query], normalize_embeddings=True)

                    # 编码 corpus（批量处理，不使用 prompt）
                    doc_embs = model.encode(corpus, normalize_embeddings=True, batch_size=bsz)

                    # 计算相似度得分（使用模型自带的 similarity 方法）
                    scores = model.similarity(q_emb, doc_embs).squeeze(0)

                    # 确保是 torch tensor
                    if not isinstance(scores, torch.Tensor):
                        scores = torch.from_numpy(scores) if isinstance(scores, np.ndarray) else torch.tensor(scores)

            elif retriever == 'flat-qwen3-4b':
                # 使用官方推荐的 SentenceTransformer 编码方式（与 8B 相同）
                # Query 使用 prompt_name="query"，Document 不使用 prompt
                model = self.retriever_model

                with torch.no_grad():
                    # 编码 query（优先使用自定义 prompt，其次使用官方 prompt）
                    if self.custom_query_prompt is not None:
                        q_emb = model.encode([query], prompt=self.custom_query_prompt, normalize_embeddings=True)
                    elif self.args.use_query_prompt:
                        q_emb = model.encode([query], prompt_name="query", normalize_embeddings=True)
                    else:
                        q_emb = model.encode([query], normalize_embeddings=True)

                    # 编码 corpus（批量处理，不使用 prompt）
                    doc_embs = model.encode(corpus, normalize_embeddings=True, batch_size=bsz)

                    # 计算相似度得分（使用模型自带的 similarity 方法）
                    scores = model.similarity(q_emb, doc_embs).squeeze(0)

                    # 确保是 torch tensor
                    if not isinstance(scores, torch.Tensor):
                        scores = torch.from_numpy(scores) if isinstance(scores, np.ndarray) else torch.tensor(scores)

            elif retriever == 'flat-qwen3-0.6b':
                # Qwen3-Embedding-0.6B 编码方式（与 4B/8B 相同）
                model = self.retriever_model

                with torch.no_grad():
                    # 编码 query（优先使用自定义 prompt，其次使用官方 prompt）
                    if self.custom_query_prompt is not None:
                        q_emb = model.encode([query], prompt=self.custom_query_prompt, normalize_embeddings=True)
                    elif self.args.use_query_prompt:
                        q_emb = model.encode([query], prompt_name="query", normalize_embeddings=True)
                    else:
                        q_emb = model.encode([query], normalize_embeddings=True)

                    # 编码 corpus（批量处理，不使用 prompt）
                    doc_embs = model.encode(corpus, normalize_embeddings=True, batch_size=bsz)

                    # 计算相似度得分（使用模型自带的 similarity 方法）
                    scores = model.similarity(q_emb, doc_embs).squeeze(0)

                    # 确保是 torch tensor
                    if not isinstance(scores, torch.Tensor):
                        scores = torch.from_numpy(scores) if isinstance(scores, np.ndarray) else torch.tensor(scores)

            elif retriever == 'flat-nv-embed':
                # 使用官方推荐的 NV-Embed-v2 编码方式
                # 需要添加 EOS token 和自定义 instruction
                model = self.retriever_model

                # 定义任务 instruction（根据 LongMemEval 的检索任务特点定制）
                task_instruction = "Given a question, retrieve relevant conversation history that helps answer the question"
                if self.args.use_query_prompt:
                    query_prefix = "Instruct: " + task_instruction + "\nQuery: "
                else:
                    query_prefix = ""

                # 辅助函数：添加 EOS token
                def add_eos(input_examples):
                    if isinstance(input_examples, str):
                        return input_examples + model.tokenizer.eos_token
                    return [example + model.tokenizer.eos_token for example in input_examples]

                with torch.no_grad():
                    # 编码 query（添加 EOS token 和 instruction prompt）
                    query_with_eos = add_eos(query)
                    q_emb = model.encode(query_with_eos, batch_size=1, prompt=query_prefix, normalize_embeddings=True)

                    # 编码 corpus（添加 EOS token，批量处理，不使用 prompt）
                    corpus_with_eos = add_eos(corpus)
                    doc_embs = model.encode(corpus_with_eos, batch_size=bsz, normalize_embeddings=True)

                    # 计算相似度得分
                    if len(q_emb.shape) == 1:
                        q_emb = q_emb.reshape(1, -1)
                    if isinstance(q_emb, np.ndarray):
                        scores = (q_emb @ doc_embs.T).squeeze(0)
                        scores = torch.from_numpy(scores)
                    else:
                        scores = (q_emb @ doc_embs.T).squeeze(0)
                        if not isinstance(scores, torch.Tensor):
                            scores = torch.tensor(scores)

            elif retriever == 'flat-mxbai':
                # 使用官方推荐的 mxbai-embed-large-v1 编码方式
                model = self.retriever_model

                with torch.no_grad():
                    # 编码 query（根据 use_query_prompt 参数决定是否使用 prompt）
                    if self.args.use_query_prompt:
                        q_emb = model.encode([query], prompt_name="query", normalize_embeddings=True)
                    else:
                        q_emb = model.encode([query], normalize_embeddings=True)

                    # 编码 corpus（批量处理，不使用 prompt）
                    doc_embs = model.encode(corpus, normalize_embeddings=True, batch_size=bsz)

                    # 计算相似度得分
                    scores = (q_emb @ doc_embs.T).squeeze(0)

                    # 确保是 torch tensor
                    if not isinstance(scores, torch.Tensor):
                        scores = torch.from_numpy(scores) if isinstance(scores, np.ndarray) else torch.tensor(scores)

            elif retriever == 'flat-mxbai-xsmall':
                # mxbai-embed-xsmall-v1 编码方式
                # 这是一个对称模型，query 和 document 都不使用 prompt
                model = self.retriever_model

                with torch.no_grad():
                    # 编码 query（不使用 prompt，对称模型）
                    q_emb = model.encode([query], normalize_embeddings=True)

                    # 编码 corpus（批量处理）
                    doc_embs = model.encode(corpus, normalize_embeddings=True, batch_size=bsz)

                    # 计算相似度得分
                    scores = (q_emb @ doc_embs.T).squeeze(0)

                    # 确保是 torch tensor
                    if not isinstance(scores, torch.Tensor):
                        scores = torch.from_numpy(scores) if isinstance(scores, np.ndarray) else torch.tensor(scores)

            elif retriever == 'flat-gte-qwen1.5':
                # gte-Qwen1.5-7B-instruct 编码方式
                # 非对称模型，query 使用 prompt_name="query"
                model = self.retriever_model

                with torch.no_grad():
                    # 编码 query（根据 use_query_prompt 参数决定是否使用 prompt）
                    if self.args.use_query_prompt:
                        q_emb = model.encode([query], prompt_name="query", normalize_embeddings=True)
                    else:
                        q_emb = model.encode([query], normalize_embeddings=True)

                    # 编码 corpus（批量处理，不使用 prompt）
                    doc_embs = model.encode(corpus, normalize_embeddings=True, batch_size=bsz)

                    # 计算相似度得分
                    scores = (q_emb @ doc_embs.T).squeeze(0)

                    # 确保是 torch tensor
                    if not isinstance(scores, torch.Tensor):
                        scores = torch.from_numpy(scores) if isinstance(scores, np.ndarray) else torch.tensor(scores)

            elif retriever == 'flat-bge-large-en':
                # bge-large-en-v1.5 编码方式
                # 非对称模型，官方推荐在 query 前添加 prompt
                model = self.retriever_model

                with torch.no_grad():
                    # 官方推荐的英文检索 prompt
                    if self.args.use_query_prompt:
                        bge_query_prompt = "Represent this sentence for searching relevant passages: "
                    else:
                        bge_query_prompt = ""
                    q_emb = model.encode([bge_query_prompt + query], normalize_embeddings=True)

                    # 编码 corpus（批量处理，不使用 prompt）
                    doc_embs = model.encode(corpus, normalize_embeddings=True, batch_size=bsz)

                    # 计算相似度得分
                    scores = (q_emb @ doc_embs.T).squeeze(0)

                    # 确保是 torch tensor
                    if not isinstance(scores, torch.Tensor):
                        scores = torch.from_numpy(scores) if isinstance(scores, np.ndarray) else torch.tensor(scores)

            elif retriever == 'flat-llm-embedder':
                # llm-embedder 编码方式
                # 对称模型，使用默认方式编码
                model = self.retriever_model

                with torch.no_grad():
                    # 编码 query（不使用 prompt）
                    q_emb = model.encode([query], normalize_embeddings=True)

                    # 编码 corpus（批量处理）
                    doc_embs = model.encode(corpus, normalize_embeddings=True, batch_size=bsz)

                    # 计算相似度得分
                    scores = (q_emb @ doc_embs.T).squeeze(0)

                    # 确保是 torch tensor
                    if not isinstance(scores, torch.Tensor):
                        scores = torch.from_numpy(scores) if isinstance(scores, np.ndarray) else torch.tensor(scores)

            elif retriever == 'flat-e5-large-v2':
                # e5-large-v2 编码方式
                # 非对称模型，需要添加 "query: " 和 "passage: " 前缀
                model = self.retriever_model

                with torch.no_grad():
                    # 编码 query（添加 "query: " 前缀）
                    q_emb = model.encode(["query: " + query], normalize_embeddings=True)

                    # 编码 corpus（添加 "passage: " 前缀，批量处理）
                    corpus_with_prefix = ["passage: " + doc for doc in corpus]
                    doc_embs = model.encode(corpus_with_prefix, normalize_embeddings=True, batch_size=bsz)

                    # 计算相似度得分
                    scores = (q_emb @ doc_embs.T).squeeze(0)

                    # 确保是 torch tensor
                    if not isinstance(scores, torch.Tensor):
                        scores = torch.from_numpy(scores) if isinstance(scores, np.ndarray) else torch.tensor(scores)

            elif retriever == 'flat-gte-large-en-v1.5':
                # gte-large-en-v1.5 编码方式
                # 对称模型，不需要特殊的 query prompt
                model = self.retriever_model

                with torch.no_grad():
                    # 编码 query（对称模型，不使用 prompt）
                    q_emb = model.encode([query], normalize_embeddings=True)

                    # 编码 corpus（批量处理）
                    doc_embs = model.encode(corpus, normalize_embeddings=True, batch_size=bsz)

                    # 计算相似度得分
                    scores = (q_emb @ doc_embs.T).squeeze(0)

                    # 确保是 torch tensor
                    if not isinstance(scores, torch.Tensor):
                        scores = torch.from_numpy(scores) if isinstance(scores, np.ndarray) else torch.tensor(scores)

            else:
                raise NotImplementedError

            return scores.argsort(descending=True)

        else:
            raise NotImplementedError


def process_item_flat_index(data, granularity, sess_id, timestamp):
    corpus = []

    if granularity == 'session':
        text = ' '.join([interact['content'] for interact in data if interact['role'] == 'user'])
        corpus.append(text)
        ids = [sess_id]
        if 'answer' in sess_id and all([not turn['has_answer'] for turn in [x for x in data if x['role'] == 'user']]):
            ids = [sess_id.replace('answer', 'noans')]
    elif granularity == 'turn':
        ids = []
        for i_turn, turn in enumerate(data):
            if turn['role'] == 'user':
                corpus.append(turn['content'])
                if 'answer' not in sess_id:
                    ids.append(sess_id + '_' + str(i_turn+1))
                else:
                    assert 'has_answer' in turn
                    assert turn['has_answer'] in [True, False]
                    if turn['has_answer']:
                        ids.append(sess_id + '_' + str(i_turn+1))
                    else:
                        ids.append((sess_id + '_' + str(i_turn+1)).replace('answer', 'noans'))
                        assert 'answer' not in ids[-1]
    else:
        raise NotImplementedError

    return corpus, ids, [timestamp for _ in corpus]


def batch_get_retrieved_context_and_eval(entry_list, args, index_expansion_result_cache=None, noise_templates=None, custom_query_prompt=None):
    gpu_id = int(mp.current_process().name.split('-')[-1]) - 1
    if args.retriever in ['flat-bm25', 'flat-contriever', 'flat-stella', 'flat-gte', 'flat-gemma', 'flat-qwen3', 'flat-qwen3-4b', 'flat-qwen3-0.6b', 'flat-nv-embed', 'flat-mxbai', 'flat-mxbai-xsmall', 'flat-gte-qwen1.5', 'flat-bge-large-en', 'flat-llm-embedder', 'flat-e5-large-v2', 'flat-gte-large-en-v1.5', 'oracle']:
        retriever_master = DenseRetrievalMaster(args, gpu_id=gpu_id, custom_query_prompt=custom_query_prompt)
    else:
        raise NotImplementedError

    results = []
    for entry in tqdm(entry_list):
        # step 1: prepare corpus index (with potential index expansion)
        corpus, corpus_ids, corpus_timestamps = [], [], []
        for cur_sess_id, sess_entry, ts in zip(entry['haystack_session_ids'], entry['haystack_sessions'], entry['haystack_dates']):
            cur_items, cur_ids, cur_ts = process_item_flat_index(sess_entry, args.granularity, cur_sess_id, ts)
            corpus += cur_items
            corpus_ids += cur_ids
            corpus_timestamps += cur_ts

        # Index expansion
        if args.index_expansion_method != 'none':
            if index_expansion_result_cache is not None:
                if 'session' in args.index_expansion_method:
                    for cur_sess_id, sess_entry, ts in zip(entry['haystack_session_ids'], entry['haystack_sessions'], entry['haystack_dates']):
                        cur_item_expansions = fetch_expansion_from_cache(index_expansion_result_cache, cur_sess_id)
                        corpus, corpus_ids, corpus_timestamps = resolve_expansion(args.index_expansion_method, args.index_expansion_result_join_mode,
                                                                                  corpus, corpus_ids, corpus_timestamps,
                                                                                  cur_item_expansions, cur_sess_id, ts)
                elif 'turn' in args.index_expansion_method:
                    for cur_sess_id, sess_entry, ts in zip(entry['haystack_session_ids'], entry['haystack_sessions'], entry['haystack_dates']):
                        for cur_turn_id, cur_turn_content in enumerate(sess_entry):
                            if cur_turn_content['role'] == 'user':
                                cur_item_expansions = fetch_expansion_from_cache(index_expansion_result_cache, cur_sess_id + f'_{cur_turn_id+1}')
                                corpus, corpus_ids, corpus_timestamps = resolve_expansion(args.index_expansion_method, args.index_expansion_result_join_mode,
                                                                                          corpus, corpus_ids, corpus_timestamps,
                                                                                          cur_item_expansions, cur_sess_id + f'_{cur_turn_id+1}', ts)
                else:
                    raise NotImplementedError
            else:
                raise NotImplementedError

        # INJECT NOISE HERE (before retrieval)
        original_corpus_size = len(corpus)
        if noise_templates is not None and (args.noise_injection_mode == 'fixed' or args.noise_ratio > 0):
            corpus, corpus_ids, corpus_timestamps = inject_noise_into_corpus(
                corpus, corpus_ids, corpus_timestamps,
                noise_templates,
                args.noise_ratio,
                args.noise_injection_mode,
                args.noise_strategy,
                entry['question_id'],
                args.noise_seed
            )

        # Determine correct documents
        correct_docs = list(set([doc_id for doc_id in corpus_ids if "answer" in doc_id]))

        # step 2: run retrieval
        query = entry['question']
        if args.retriever in ['flat-bm25', 'flat-contriever', 'flat-stella', 'flat-gte', 'flat-gemma', 'flat-qwen3', 'flat-qwen3-4b', 'flat-qwen3-0.6b', 'flat-nv-embed', 'flat-mxbai', 'flat-mxbai-xsmall', 'flat-gte-qwen1.5', 'flat-bge-large-en', 'flat-llm-embedder', 'flat-e5-large-v2', 'flat-gte-large-en-v1.5']:
            rankings = retriever_master.run_flat_retrieval(query, args.retriever, corpus)
        elif args.retriever in ['oracle']:
            correct_idx, incorrect_idx = [], []
            for i_doc, cid in enumerate(corpus_ids):
                if cid in correct_docs:
                    correct_idx.append(i_doc)
                else:
                    incorrect_idx.append(i_doc)
            rankings = correct_idx + incorrect_idx
        else:
            raise NotImplementedError

        # step 3: record evaluation metrics
        ranked_items = [
            build_ranked_item(
                corpus_ids[rid],
                corpus[rid],
                corpus_timestamps[rid],
                output_mode=args.output_mode,
                noise_preview_chars=args.noise_preview_chars,
            )
            for rid in rankings
        ]

        cur_results = build_result_entry(
            entry=entry,
            query=query,
            ranked_items=ranked_items,
            original_corpus_size=original_corpus_size,
            noise_templates=noise_templates,
            args=args,
        )

        for k in [1, 3, 5, 10, 30, 50]:
            recall_any, recall_all, ndcg_any = evaluate_retrieval(rankings, correct_docs, corpus_ids, k=k)
            cur_results['retrieval_results']['metrics'][args.granularity].update({
                'recall_any@{}'.format(k): recall_any,
                'recall_all@{}'.format(k): recall_all,
                'ndcg_any@{}'.format(k): ndcg_any
            })
            if args.granularity == 'turn':
                recall_any, recall_all, ndcg_any = evaluate_retrieval_turn2session(rankings, correct_docs, corpus_ids, k=k)
                cur_results['retrieval_results']['metrics']['session'].update({
                    'recall_any@{}'.format(k): recall_any,
                    'recall_all@{}'.format(k): recall_all,
                    'ndcg_any@{}'.format(k): ndcg_any
                })

            # Calculate noise ranking statistics
            noise_ranks = [i for i, rid in enumerate(rankings) if corpus_ids[rid].startswith('NOISE_')]
            if noise_ranks:
                cur_results['retrieval_results']['metrics'][args.granularity].update({
                    'noise_in_top@{}'.format(k): sum(1 for r in noise_ranks if r < k),
                    'noise_highest_rank@{}'.format(k): min(noise_ranks) + 1 if noise_ranks else None,
                })

        results.append(cur_results)

    return results


def main(args):
    check_args(args)

    # Load custom query prompt if specified
    custom_query_prompt = get_custom_query_prompt(args)

    # Load noise templates if specified
    noise_templates = None
    if args.noise_template_file is not None:
        noise_templates = load_noise_templates(args.noise_template_file, args.noise_categories)
        print(f"Loaded {len(noise_templates)} noise templates")

    outfile_prefix = get_outfile_prefix(args)

    # 处理 index_expansion_result_cache 为 none 的情况
    if args.index_expansion_result_cache is not None and args.index_expansion_result_cache != 'none':
        base_out_file_ls = os.path.basename(args.index_expansion_result_cache).split('.')
        base_out_file = ''
        for file_num in range(0, len(base_out_file_ls)-1):
            base_out_file = base_out_file + base_out_file_ls[file_num]
    else:
        base_out_file = "baseline"

    # Add noise info to output filename
    if noise_templates is not None:
        if args.noise_injection_mode == 'fixed':
            noise_suffix = f"_noiseFIXED_{args.noise_strategy}"
        else:
            noise_suffix = f"_noise{args.noise_ratio}_{args.noise_strategy}"
        if args.noise_categories:
            noise_suffix += f"_{'_'.join(args.noise_categories[:2])}"  # Include first 2 categories in filename
    else:
        noise_suffix = ""

    # 确保输出目录存在
    os.makedirs(args.out_dir, exist_ok=True)

    out_file = args.out_dir + '/' + outfile_prefix + '_retrievallog_{}_{}{}' .format(base_out_file, args.retriever, noise_suffix)
    out_f = open(out_file, 'w')

    # load data and cache
    in_data = json.load(open(args.in_file))
    n_has_abstention = len([x for x in in_data if '_abs' in x['question_id']])
    if n_has_abstention > 0:
        print("Warning: found {} abstention instances within the data".format(n_has_abstention))

    index_expansion_result_cache = None
    if args.index_expansion_result_cache is not None and args.index_expansion_result_cache != 'none':
        index_expansion_result_cache = json.load(open(args.index_expansion_result_cache))
        print("Loaded pre-computed expansions from", args.index_expansion_result_cache)

    # multiprocessing
    num_processes = torch.cuda.device_count()
    if 'bm25' in args.retriever:
        num_processes = 10
    
    print('Setting num processes = {} with retriever {}'.format(num_processes, args.retriever))
    mp.set_start_method('spawn')
    pool = mp.Pool(num_processes)
    worker = partial(batch_get_retrieved_context_and_eval, args=args,
                     index_expansion_result_cache=index_expansion_result_cache,
                     noise_templates=noise_templates,
                     custom_query_prompt=custom_query_prompt)

    # chunk the data into batches
    in_data_chunked = []
    chunk_size = len(in_data) // num_processes
    remainder = len(in_data) % num_processes
    start = 0
    for i in range(num_processes):
        end = start + chunk_size + (1 if i < remainder else 0)
        in_data_chunked.append(in_data[start:end])
        start = end

    results = []
    for d in pool.imap_unordered(worker, in_data_chunked):
        results += d

    pool.close()

    # log
    averaged_results = {
        'session': {},
        'turn': {}
    }
    ignored_qs_abstention, ignored_qs_no_target = set(), set()
    for t in ['session', 'turn']:
        for k in results[0]['retrieval_results']['metrics'][t]:
            try:
                results_list = []
                for eval_entry in results:
                    # will skip abstention instances for reporting the metric
                    if is_abstention_entry(eval_entry):
                        ignored_qs_abstention.add(eval_entry['question_id'])
                        continue
                    # will also skip instances with no target labels
                    if not has_target_entry(eval_entry):
                        ignored_qs_no_target.add(eval_entry['question_id'])
                        continue
                    results_list.append(eval_entry['retrieval_results']['metrics'][t][k])

                averaged_results[t][k] = np.mean(results_list)
            except:
                continue
    print('Ignored {} instances due to abstention: {}'.format(len(ignored_qs_abstention), ignored_qs_abstention))
    print('Additionally ignored {} instances due to no target turns from the user side: {}'.format(len(ignored_qs_no_target), ignored_qs_no_target))
    print(json.dumps(averaged_results, indent=2))

    # save results
    meta_file = out_file + '.meta.json'
    run_metadata = build_run_metadata(
        args=args,
        out_file=out_file,
        custom_query_prompt=custom_query_prompt,
        noise_templates=noise_templates,
        in_data=in_data,
        results=results,
        averaged_results=averaged_results,
        ignored_qs_abstention=ignored_qs_abstention,
        ignored_qs_no_target=ignored_qs_no_target,
    )

    for entry in results:
        print(json.dumps(entry, ensure_ascii=False), file=out_f)

    out_f.close()
    with open(meta_file, 'w', encoding='utf-8') as meta_f:
        json.dump(run_metadata, meta_f, ensure_ascii=False, indent=2)
    print(f"\nResults saved to: {out_file}")
    print(f"Metadata saved to: {meta_file}")


if __name__ == '__main__':
    args = parse_args()
    main(args)
