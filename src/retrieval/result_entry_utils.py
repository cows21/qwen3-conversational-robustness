from __future__ import annotations

from typing import Any, Dict


def is_abstention_entry(entry: Dict[str, Any]) -> bool:
    if 'is_abstention' in entry:
        return bool(entry['is_abstention'])
    return '_abs' in entry.get('question_id', '')


def has_target_entry(entry: Dict[str, Any]) -> bool:
    if 'has_target' in entry:
        return bool(entry['has_target'])

    haystack_sessions = entry.get('haystack_sessions') or []
    for sess in haystack_sessions:
        for turn in sess:
            if isinstance(turn, dict) and turn.get('role') == 'user' and turn.get('has_answer', False):
                return True
    return False
