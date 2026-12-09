"""Tests for LastBitmaskCache, get_last_rejected_token_ids(), and persistent BatchGrammarMatcher."""

import sys

import pytest
import torch

import xgrammar as xgr
from xgrammar.testing import _get_masked_tokens_from_bitmask


def _assert_matches_uncached_and_sparse(
    matcher: xgr.GrammarMatcher, vocab_size: int
) -> tuple[bool, list[int]]:
    bm_cached = xgr.allocate_token_bitmask(1, vocab_size)
    need_cached = matcher.fill_next_token_bitmask(bm_cached, 0)
    sparse = matcher.get_last_rejected_token_ids()

    expected_zeros = _get_masked_tokens_from_bitmask(bm_cached, vocab_size, 0)
    assert need_cached == (len(expected_zeros) > 0)
    if len(expected_zeros) <= 64:
        assert sparse == expected_zeros
        assert sparse == sorted(sparse)
        # Mutating the returned list must not corrupt internal cached state.
        if sparse is not None:
            sparse.append(-999)
            assert matcher.get_last_rejected_token_ids() == expected_zeros
    else:
        assert sparse is None

    # Compare against uncached path (debug_print=True bypasses LastBitmaskCache) on a fork.
    forked = matcher.fork()
    bm_ref = xgr.allocate_token_bitmask(1, vocab_size)
    need_ref = forked.fill_next_token_bitmask(bm_ref, 0, debug_print=True)
    assert need_cached == need_ref
    assert torch.equal(bm_cached, bm_ref)
    if len(expected_zeros) <= 64:
        assert forked.get_last_rejected_token_ids() == expected_zeros
    else:
        assert forked.get_last_rejected_token_ids() is None

    return need_cached, expected_zeros


@pytest.mark.parametrize("num_rejected", [0, 1, 21, 63, 64, 65, 80])
@pytest.mark.parametrize("vocab_size", [96, 100, 129])
def test_sparse_rejected_boundary_and_vocab_sizes(num_rejected: int, vocab_size: int):
    # Build a vocabulary of single-byte / distinct tokens where we control exact rejected count.
    vocab = [f"tok{i:03d}" for i in range(vocab_size - 1)] + ["</s>"]
    stop_id = vocab_size - 1
    info = xgr.TokenizerInfo(vocab, stop_token_ids=[stop_id])

    # Allow (vocab_size - num_rejected) tokens: if num_rejected == 0, allow all tokens including stop
    # via root ::= "" | (tok000 | ...)+ after accepting one token.
    if num_rejected == 0:
        grammar = xgr.Grammar.from_ebnf(
            'root ::= "" | (' + " | ".join(f'"{t}"' for t in vocab[:-1]) + ")+"
        )
    else:
        # Stop token is rejected before completion if root requires >= 1 token; reject
        # (num_rejected - 1) ordinary tokens + stop_id.
        allowed_ordinary = vocab[: vocab_size - num_rejected]
        assert len(allowed_ordinary) >= 1
        grammar = xgr.Grammar.from_ebnf(
            "root ::= (" + " | ".join(f'"{t}"' for t in allowed_ordinary) + ")"
        )

    cg = xgr.GrammarCompiler(info).compile_grammar(grammar)
    m = xgr.GrammarMatcher(cg)
    assert m.get_last_rejected_token_ids() is None

    bm = xgr.allocate_token_bitmask(1, vocab_size)
    need = m.fill_next_token_bitmask(bm, 0)
    zeros = _get_masked_tokens_from_bitmask(bm, vocab_size, 0)
    assert len(zeros) == num_rejected
    assert need == (num_rejected > 0)

    got = m.get_last_rejected_token_ids()
    if num_rejected <= 64:
        assert got == zeros
        assert got == sorted(got)
    else:
        assert got is None

    # Repeat fill hits cache and returns identical sparse list.
    need2 = m.fill_next_token_bitmask(bm, 0)
    assert need2 == need
    assert m.get_last_rejected_token_ids() == got


def test_sparse_rejected_cleared_on_state_mutations():
    vocab = ["a", "b", "c", "</s>"]
    info = xgr.TokenizerInfo(vocab, stop_token_ids=[3])
    cg = xgr.GrammarCompiler(info).compile_grammar(xgr.Grammar.from_regex("(a|b|c)+"))
    m = xgr.GrammarMatcher(cg)
    bm = xgr.allocate_token_bitmask(1, len(vocab))

    assert m.get_last_rejected_token_ids() is None
    assert m.fill_next_token_bitmask(bm, 0) is True
    assert m.get_last_rejected_token_ids() == [3]

    # accept_token clears last_fill
    assert m.accept_token(0) is True
    assert m.get_last_rejected_token_ids() is None
    assert m.fill_next_token_bitmask(bm, 0) is False
    assert m.get_last_rejected_token_ids() == []

    # accept_string clears last_fill
    assert m.accept_string("b") is True
    assert m.get_last_rejected_token_ids() is None
    assert m.fill_next_token_bitmask(bm, 0) is False
    assert m.get_last_rejected_token_ids() == []

    # rollback clears last_fill
    m.rollback(1)
    assert m.get_last_rejected_token_ids() is None
    assert m.fill_next_token_bitmask(bm, 0) is False
    assert m.get_last_rejected_token_ids() == []

    # reset clears last_fill and cache
    m.reset()
    assert m.get_last_rejected_token_ids() is None
    assert m.fill_next_token_bitmask(bm, 0) is True
    assert m.get_last_rejected_token_ids() == [3]


def test_cache_soundness_stop_token_as_terminal_and_rollback():
    # Stop token "END" is also a grammar terminal in rule `sub`, called from two parent contexts:
    #   "a" sub "b"  -> consuming "END" completes `sub` but NOT root!
    #   "c" sub      -> consuming "END" completes `sub` AND completes root!
    vocab = ["a", "b", "c", "END", "x"]
    info = xgr.TokenizerInfo(vocab, stop_token_ids=[3])
    ebnf = r'''
root ::= "a" sub "b" | "c" sub
sub ::= "END" | "x"
'''
    cg = xgr.GrammarCompiler(info).compile_grammar(ebnf)

    for terminate_without_stop in (False, True):
        m = xgr.GrammarMatcher(cg, terminate_without_stop_token=terminate_without_stop)
        _assert_matches_uncached_and_sparse(m, len(vocab))

        # Enter first parent context: "a" -> sub (END must NOT be accepted because "b" follows)
        assert m.accept_token(0)
        _, zeros_a = _assert_matches_uncached_and_sparse(m, len(vocab))
        assert 3 in zeros_a  # stop token END cannot complete root here

        # Roll back and enter second parent context: "c" -> sub (END MUST be accepted as terminal!)
        m.rollback(1)
        assert m.accept_token(2)
        _, zeros_c = _assert_matches_uncached_and_sparse(m, len(vocab))
        assert 3 not in zeros_c  # stop token END completes root here!

        # Roll back again and re-verify first parent context
        m.rollback(1)
        assert m.accept_token(0)
        _, zeros_a2 = _assert_matches_uncached_and_sparse(m, len(vocab))
        assert zeros_a2 == zeros_a


def test_cache_soundness_counted_repetition_and_fork():
    vocab = ["a", "aa", "b", "</s>"]
    info = xgr.TokenizerInfo(vocab, stop_token_ids=[3])
    cg = xgr.GrammarCompiler(info).compile_regex(r"a{2,4}b")
    m = xgr.GrammarMatcher(cg)

    _assert_matches_uncached_and_sparse(m, len(vocab))
    assert m.accept_token(0)  # "a" (1)
    _assert_matches_uncached_and_sparse(m, len(vocab))
    m_fork = m.fork()
    assert m_fork.get_last_rejected_token_ids() == m.get_last_rejected_token_ids()

    assert m.accept_token(1)  # "aaa" (3)
    _assert_matches_uncached_and_sparse(m, len(vocab))
    assert m.accept_token(0)  # "aaaa" (4 - upper bound reached, only "b" valid)
    _, zeros_max = _assert_matches_uncached_and_sparse(m, len(vocab))
    assert 0 in zeros_max and 1 in zeros_max and 2 not in zeros_max

    # Forked matcher remains unaffected at count=1
    _, zeros_fork = _assert_matches_uncached_and_sparse(m_fork, len(vocab))
    assert 0 not in zeros_fork

    # Rollback across repetition counts must match uncached at every step
    m.rollback(2)
    _assert_matches_uncached_and_sparse(m, len(vocab))


def test_cache_bypass_on_budget_rules():
    vocab = ["a", "b", "Z", "</s>"]
    info = xgr.TokenizerInfo(vocab, stop_token_ids=[3])
    lark_tok = 'start: body "Z"\nbody[max_tokens=2]: /[ab]+/\n'
    lark_char = 'start: body "Z"\nbody[max_chars=2]: /[ab]+/\n'

    for lark in (lark_tok, lark_char):
        cg = xgr.GrammarCompiler(info).compile_lark(lark)
        m = xgr.GrammarMatcher(cg)
        _assert_matches_uncached_and_sparse(m, len(vocab))
        assert m.accept_token(0)
        _assert_matches_uncached_and_sparse(m, len(vocab))
        assert m.accept_token(1)
        # Budget exhausted: only "Z" is allowed
        _, zeros = _assert_matches_uncached_and_sparse(m, len(vocab))
        assert 0 in zeros and 1 in zeros and 2 not in zeros
        m.rollback(1)
        _assert_matches_uncached_and_sparse(m, len(vocab))


def test_batch_grammar_matcher_persistent_pool_reuse_and_recovery():
    vocab = ["a", "b", "c", "</s>"]
    info = xgr.TokenizerInfo(vocab, stop_token_ids=[3])
    compiler = xgr.GrammarCompiler(info)
    cgs = [
        compiler.compile_regex("a+b"),
        compiler.compile_regex("b+c"),
        compiler.compile_regex("c+a"),
        compiler.compile_regex("(a|b)+"),
    ]

    for max_threads in (1, 2, 4):
        bgm = xgr.BatchGrammarMatcher(max_threads=max_threads)
        matchers = [xgr.GrammarMatcher(cg) for cg in cgs]
        bm = xgr.allocate_token_bitmask(len(matchers), len(vocab))

        # Empty batch is a clean no-op
        bgm.batch_fill_next_token_bitmask([], bm)

        # Single matcher fast path
        bgm.batch_fill_next_token_bitmask([matchers[0]], bm, indices=[0])
        assert _get_masked_tokens_from_bitmask(bm, len(vocab), 0) == [1, 2, 3]

        # Repeated calls across multiple steps & shuffled indices reuse the persistent pool
        for step in range(5):
            indices = [3, 1, 0, 2] if step % 2 else None
            bgm.batch_fill_next_token_bitmask(matchers, bm, indices=indices)
            for i, m in enumerate(matchers):
                row = indices[i] if indices is not None else i
                ref = xgr.allocate_token_bitmask(1, len(vocab))
                m.fill_next_token_bitmask(ref, 0, debug_print=True)
                assert torch.equal(bm[row], ref[0])
            xgr.BatchGrammarMatcher.batch_accept_token(matchers, [0, 1, 2, 0])

        # Verify exception in worker surfaces on calling thread AND pool remains reusable afterwards
        terminated = xgr.GrammarMatcher(cgs[3])
        assert terminated.accept_token(0)
        assert terminated.accept_token(3)
        assert terminated.is_terminated()
        with pytest.raises(RuntimeError):
            bgm.batch_fill_next_token_bitmask([matchers[0], terminated, matchers[1]], bm)

        # Subsequent valid call on the SAME BatchGrammarMatcher succeeds cleanly
        bgm.batch_fill_next_token_bitmask(matchers, bm)
        for i, m in enumerate(matchers):
            ref = xgr.allocate_token_bitmask(1, len(vocab))
            m.fill_next_token_bitmask(ref, 0, debug_print=True)
            assert torch.equal(bm[i], ref[0])


if __name__ == "__main__":
    pytest.main(sys.argv)
