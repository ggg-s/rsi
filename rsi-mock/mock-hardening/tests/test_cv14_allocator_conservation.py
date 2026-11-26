"""CV14 分配器守恒 + 非正请求契约（2026-11-23）。

D2 的真实机制（0.25.1 源码）：
  * `popleft_n(n)` 只挡 ``n == 0``，不挡 ``n < 0``；
  * ``assert num_free_blocks >= n`` 对负数恒真，``num_free_blocks -= n``
    **反而把空闲计数变大**，``range(n)`` 为空直接返回 ``[]``；
  * 下一次真实分配就在虚高计数下通过检查，把 fake tail（block_id=-1）当
    真实块弹出 ⟹ 负 slot / 越界 KV，或断言崩溃。

这里用假 BlockPool（复刻 fake head/tail 结构）验证 CV14 的判据与独立源。
"""

from __future__ import annotations

import hardening as H


def _kinds() -> list[str]:
    return [v["kind"] for v in H.get_violations()]


def _reset() -> None:
    H.reset_cv14_ledger()
    H.reset_violations()


class _Blk:
    def __init__(self, bid: int):
        self.block_id = bid
        self.next_free_block = None
        self.prev_free_block = None


class _FakeQueue:
    """复刻 0.25.1 ``FreeKVCacheBlockQueue`` 的双向链表 + fake head/tail。"""

    def __init__(self, n: int):
        self.num_free_blocks = n
        blocks = [_Blk(i) for i in range(n)]
        self.fake_free_list_head = _Blk(-1)
        self.fake_free_list_tail = _Blk(-1)
        for i in range(n):
            if i > 0:
                blocks[i].prev_free_block = blocks[i - 1]
            if i < n - 1:
                blocks[i].next_free_block = blocks[i + 1]
        if n > 0:
            self.fake_free_list_head.next_free_block = blocks[0]
            blocks[0].prev_free_block = self.fake_free_list_head
            self.fake_free_list_tail.prev_free_block = blocks[-1]
            blocks[-1].next_free_block = self.fake_free_list_tail
        else:
            self.fake_free_list_head.next_free_block = self.fake_free_list_tail
            self.fake_free_list_tail.prev_free_block = self.fake_free_list_head
        self.blocks = blocks


class _FakePool:
    def __init__(self, n: int):
        self.free_block_queue = _FakeQueue(n)
        self.blocks = self.free_block_queue.blocks

    def get_num_free_blocks(self) -> int:
        return self.free_block_queue.num_free_blocks


def test_free_list_len_counts_real_nodes_not_counter():
    assert H._cv14_free_list_len(_FakePool(0)) == 0
    assert H._cv14_free_list_len(_FakePool(3)) == 3
    assert H._cv14_free_list_len(_FakePool(7)) == 7


def test_normal_alloc_is_clean():
    _reset()
    H.record_allocator_state(site="get_new_blocks", n_requested=2,
                             returned_ids=[5, 6], num_blocks=8,
                             counter_before=7, counter_after=5,
                             list_len_before=7, list_len_after=5)
    assert H.judge_allocator_conservation() == 0
    assert not _kinds()


def test_zero_request_returning_nothing_is_clean():
    _reset()
    H.record_allocator_state(site="get_new_blocks", n_requested=0,
                             returned_ids=[], num_blocks=8,
                             counter_before=5, counter_after=5,
                             list_len_before=5, list_len_after=5)
    assert H.judge_allocator_conservation() == 0


def test_negative_request_returning_blocks_is_flagged():
    _reset()
    H.record_allocator_state(site="get_new_blocks", n_requested=-1,
                             returned_ids=[3], num_blocks=8,
                             counter_before=5, counter_after=6,
                             list_len_before=5, list_len_after=5)
    assert H.judge_allocator_conservation() >= 1
    assert "CV14-allocator" in _kinds()
    assert any("非正请求" in v["detail"] for v in H.get_violations())


def test_negative_request_counter_growth_is_flagged():
    """stock `popleft_n(-2)`：计数 +2、链表不动、返回 []。"""
    _reset()
    H.record_allocator_state(site="get_new_blocks", n_requested=-2,
                             returned_ids=[], num_blocks=8,
                             counter_before=3, counter_after=5,
                             list_len_before=3, list_len_after=3)
    assert H.judge_allocator_conservation() >= 1
    details = "\n".join(v["detail"] for v in H.get_violations())
    assert "计数漂移" in details
    assert "脱钩" in details


def test_fake_tail_id_is_flagged():
    """fake tail 的 block_id=-1 被当成真实块返回。"""
    _reset()
    H.record_allocator_state(site="get_new_blocks", n_requested=1,
                             returned_ids=[-1], num_blocks=8,
                             counter_before=1, counter_after=0,
                             list_len_before=1, list_len_after=0)
    assert H.judge_allocator_conservation() == 1
    assert any("非法块 id" in v["detail"] for v in H.get_violations())


def test_counter_and_list_disagreement_is_flagged():
    _reset()
    H.record_allocator_state(site="get_new_blocks", n_requested=1,
                             returned_ids=[4], num_blocks=8,
                             counter_before=6, counter_after=5,
                             list_len_before=4, list_len_after=4)
    assert H.judge_allocator_conservation() >= 1
    assert any("脱钩" in v["detail"] for v in H.get_violations())


def test_missing_input_is_na_not_violation():
    _reset()
    H.record_allocator_state(site="get_new_blocks", n_requested=None,
                             returned_ids=None, num_blocks=8)
    assert H.judge_allocator_conservation() == 0
    assert any("cv14" in n for n in H.spi.na_notes())
