"""Sequence-permutation evaluation: Levenshtein accuracy and query recall."""
from __future__ import annotations
from collections import Counter


# Covers Table 4 and the ambiguously aggregated length-2..20 queries in Table 3.
DEFAULT_QUERY_LENGTHS = tuple(range(1, 21)) + (25, 30, 40, 50)


def _validate_query_length(k):
    if not isinstance(k, int) or isinstance(k, bool) or k < 1:
        raise ValueError('k must be a positive integer')


def _query_lengths(lengths):
    # Snapshot iterators so validation and length-2..20 aggregation see the
    # same lengths as the per-length loop.
    lengths = tuple(lengths)
    for k in lengths:
        _validate_query_length(k)
    return lengths


def levenshtein(a, b):
    if len(a) < len(b): a, b = b, a
    prev = list(range(len(b)+1))
    for i, x in enumerate(a, 1):
        curr = [i]
        for j, y in enumerate(b, 1):
            curr.append(min(curr[-1]+1, prev[j]+1, prev[j-1]+(x != y)))
        prev = curr
    return prev[-1]


def edit_accuracy(gt, pred):
    if not gt: return float(not pred)
    return 1.0 - levenshtein(gt, pred) / len(gt)


def query_counts(gt, pred, k):
    """Multiset-aware contiguous k-gram recall; tests by identity, not Unicode.
    
    The paper's numeric worked example contains a counting error. For a
    5-element sequence there are 4 length-2 windows, not 5.
    """
    _validate_query_length(k)
    if len(gt) < k: return 0, 0
    pred_counts = Counter()
    for j in range(max(0, len(pred)-k+1)):
        pred_counts[tuple(pred[j:j+k])] += 1
    matched = 0
    for j in range(len(gt)-k+1):
        tup = tuple(gt[j:j+k])
        if pred_counts[tup]:
            matched += 1
            pred_counts[tup] -= 1
    return matched, len(gt)-k+1


def per_page(gt, pred, lengths=DEFAULT_QUERY_LENGTHS):
    lengths = _query_lengths(lengths)
    gt, pred = list(gt), list(pred)
    if len(set(gt)) != len(gt):
        raise ValueError('Ground-truth character instance IDs must be unique')
    if Counter(gt) != Counter(pred):
        raise ValueError('Paper evaluation requires prediction to be a full permutation of GT IDs')
    distance = levenshtein(gt, pred)
    item = {'n': len(gt), 'edit_distance': distance,
            'accuracy': 1.0 - distance / len(gt) if gt else 1.0,
            'perfect': gt == pred}
    for k in lengths:
        a, b = query_counts(gt, pred, k)
        item[f'R@{k}'] = None if b == 0 else a/b
        item[f'_matched_{k}'] = a
        item[f'_total_{k}'] = b
    return item


def summary(pages, lengths=DEFAULT_QUERY_LENGTHS):
    lengths = _query_lengths(lengths)
    pages = list(pages)
    if not pages: return {}
    total_n = sum(p['n'] for p in pages)
    data = {'pages': len(pages), 'chars': total_n,
            'macro_accuracy': sum(p['accuracy'] for p in pages) / len(pages),
            'micro_accuracy': (1.0 - sum(p['edit_distance'] for p in pages) / total_n) if total_n else 1.0,
            'perfect_page_ratio': sum(p['perfect'] for p in pages) / len(pages)}
    for k in lengths:
        if any(f'_matched_{k}' not in p or f'_total_{k}' not in p for p in pages):
            raise ValueError('summary and per_page must use the same query lengths')
        counts = [(p[f'_matched_{k}'], p[f'_total_{k}']) for p in pages]
        den = sum(x[1] for x in counts)
        data[f'R@{k}'] = sum(x[0] for x in counts) / den if den else None
    if set(range(2, 21)).issubset(lengths):
        matched = sum(p[f'_matched_{k}'] for p in pages for k in range(2, 21))
        total = sum(p[f'_total_{k}'] for p in pages for k in range(2, 21))
        data['micro_query_recall_2_20'] = matched / total if total else None
        eligible = [data[f'R@{k}'] for k in range(2, 21) if data[f'R@{k}'] is not None]
        data['macro_query_length_recall_2_20'] = sum(eligible) / len(eligible) if eligible else None
    return data
