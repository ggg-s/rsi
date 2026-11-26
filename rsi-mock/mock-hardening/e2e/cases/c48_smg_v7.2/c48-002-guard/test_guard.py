#!/usr/bin/env python3
"""C48-002 guard reachability + invariant test (pure Python, no vllm).

Anchor (C48 image, vllm-ascend 0.23.0):
  vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/config_data.py
    :1010        full_block_count = target_token_len // cache_transfer_granularity
    :1011..1015  boundary_without_hash = (
                     target_token_len > 0
                     and target_token_len % cache_transfer_granularity == 0
                     and full_block_count > len(block_hashes))
    :1016..1017  if boundary_without_hash:
                     num_tokens_to_save = len(block_hashes) * cache_transfer_granularity

  vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/pool_scheduler.py
    :112..119    H = (cache_config.hash_block_size or min(original_block_size)) * cp_scale
                 assert grouped_block_size[g] % H == 0            # for EVERY group
    :403..406    _get_group_block_size() -> grouped_block_size[g]  # already a multiple of H
    :417..425    G = cache_transfer_granularity
                    = lcm(lcm_block_size, *(grouped_block_size[g] * family_ratio(g)))
  config_data.py
    :134..142    infer_cache_family_ratio("cN") = N ; get_cache_family_granularity(b, f) = b*N

Consequence:
  * H divides every grouped block size (assert) and every family granularity
    (grouped_block_size * integer), hence H divides their lcm => H | G.  This is a
    code invariant, not an empirical coincidence: a geometry with G % H != 0 would
    have tripped the assert at scheduler construction.
  * At a G-aligned boundary N (N % G == 0) we also have N % H == 0 and
    N // H == (N // G) * (G // H).
  * block_hashes carries one hash per full H block; vLLM's list lags at most the
    last (currently being sealed) block, so len(block_hashes) >= N//H - 1.
  * Guard fires iff  N//G > len(block_hashes).  With r = G//H >= 2 and the lag
    bound, N//H - 1 = k*r - 1 >= k = N//G  => guard is always False.  (k = N//G >= 1)
  * r == 1 (G == H, e.g. single c1 group, no compression) is the only legal way
    for the boolean to fire; but then G == H makes the fallback len*G dimensionally
    correct, so the C48-002 defect (base-count * G mis-scaling) cannot manifest.

Therefore, under the audited configuration (prefix caching on, hashes present with
at most one trailing block unsealed), the buggy guard branch is UNREACHABLE.

The pure arithmetic below mirrors the two source snippets above.  It also contains
SYNTHETIC cases (G % H != 0, or len(block_hashes) < N//G) that are rejected by the
source's own assert / by the producer invariant.  Those prove the test itself is
able to detect a firing guard (i.e. it is not vacuously green).

Run:
  python3 e2e/cases/c48_smg_v7.2/c48-002-guard/test_guard.py
Exit code 0 = all invariants hold; 1 = a check failed.
"""
from __future__ import annotations

import math
import sys

HASH_BLOCK_LAG = 1  # vLLM block_hashes may miss at most the last full H block


def family_ratio(family: str | None) -> int:
    """Mirror of config_data.infer_cache_family_ratio (cN -> N, else 1)."""
    if not family or not family.startswith("c"):
        return 1
    tail = family[1:]
    return int(tail) if tail.isdigit() else 1


def hash_block_size(original: list[int], requested: int | None = None, cp_scale: int = 1) -> int:
    """Mirror of pool_scheduler:112-119."""
    base = requested if requested is not None else min(original)
    return base * cp_scale


def transfer_granularity(
    original: list[int],
    families: list[str],
    requested: int | None = None,
    cp_scale: int = 1,
) -> tuple[int, int, list[int]]:
    """Mirror of pool_scheduler:104-119 + 417-425. Returns (G, H, grouped_block_sizes)."""
    grouped = [b * cp_scale for b in original]
    h = hash_block_size(original, requested, cp_scale)
    for g in grouped:
        assert g % h == 0, f"source assert would reject: grouped={g} H={h}"
    terms = [math.lcm(*grouped)]  # lcm_block_size
    terms += [g * family_ratio(f) for g, f in zip(grouped, families)]
    return math.lcm(*terms), h, grouped


def guard_fires(n_tokens: int, g: int, n_hashes: int) -> bool:
    """config_data.py:1011-1015 (boundary_without_hash)."""
    return n_tokens > 0 and n_tokens % g == 0 and (n_tokens // g) > n_hashes


def ledger_actual(n_tokens: int, g: int, n_hashes: int) -> int:
    """What the code actually stores: default N//G*G, or len*G if the guard fires."""
    if guard_fires(n_tokens, g, n_hashes):
        return n_hashes * g
    return n_tokens // g * g


def ledger_wrong(n_tokens: int, g: int, n_hashes: int) -> int:
    """The fallback formula at :1017 (H-count * G): wrong dimension when G > H."""
    del n_tokens
    return n_hashes * g


def ledger_correct(g: int, h: int, n_hashes: int) -> int:
    """Correct retreat: group the H-granularity hashes into G blocks first."""
    scale = g // h
    return (n_hashes // scale) * g


def hashes_present(n_tokens: int, h: int, missing: int = HASH_BLOCK_LAG) -> int:
    """Producer model: one hash per full H block, at most `missing` trailing block(s) unsealed."""
    return max(0, n_tokens // h - missing)


# (name, original block sizes, cache families, requested hash_block_size, cp_scale, source)
GEOMETRIES: list[tuple[str, list[int], list[str], int | None, int, str]] = [
    # C48 GLM-5.2 sparse: full-attention group (c1) + sparse group (c8), block 128, H=128.
    ("c48_glm_2g", [128, 128], ["c1", "c8"], None, 1, "C48 GLM-5.2 GLM c1+c8"),
    # Same with only the sparse group present.
    ("glm_sparse_only", [128], ["c8"], None, 1, "GLM sparse-only (single c8 group)"),
    # 166 DSV4 6-group doc geometry: block sizes [32,32,32,32,2,8]; ratios taken from
    # the 166 stage5_gate geometry probe (g0=c4, g1=c128, rest c1). H = min = 2.
    ("166_dsv4_6g_doc", [32, 32, 32, 32, 2, 8],
     ["c4", "c128", "c1", "c1", "c1", "c1"], None, 1, "166 DSV4 6-group (doc)"),
    # 166 effectively merges the two equal 32-block groups -> 5 entries in the probe.
    ("166_dsv4_5g_probe", [32, 32, 32, 2, 8],
     ["c4", "c128", "c1", "c1", "c1"], None, 1, "166 DSV4 (stage5_gate probe)"),
    # vLLM may pass an explicit hash_block_size; DSV4's prefix-cache gcd is 2.
    ("dsv4_requested_h2", [32, 32, 32, 32, 2, 8],
     ["c4", "c128", "c1", "c1", "c1", "c1"], 2, 1, "DSV4 requested H=2"),
    # cp_scale = pcp*dcp: both block sizes and H are multiplied, ratio is preserved.
    ("c48_glm_2g_cp2", [128, 128], ["c1", "c8"], None, 2, "C48 GLM with cp_scale=2"),
    # Legal single-group c1 geometry: G == H (r == 1), the only branch that can fire.
    ("single_c1_128", [128], ["c1"], None, 1, "single c1 group, G==H"),
]


def check_geometry(name: str, original: list[int], families: list[str],
                   requested: int | None, cp_scale: int, source: str) -> list[str]:
    fails: list[str] = []
    g, h, grouped = transfer_granularity(original, families, requested, cp_scale)
    r = g // h
    print(f"\n## geometry {name}  ({source})")
    print(f"   original={original} families={families} cp_scale={cp_scale} requested_H={requested}")
    print(f"   grouped={grouped} H={h} G={g} r=G//H={r}")

    if g % h != 0:
        fails.append(f"{name}: G % H != 0 (should be impossible under source assert)")
    if any(b % h != 0 for b in grouped):
        fails.append(f"{name}: some grouped block size not divisible by H")

    # Grid: N = k*G for several k, hashes = all full blocks minus {0,1}.
    for k in (1, 2, 8, 16, 32):
        n = k * g
        for missing in (0, HASH_BLOCK_LAG):
            nh = hashes_present(n, h, missing)
            fired = guard_fires(n, g, nh)
            if r >= 2 and not fired:
                pass
            elif r >= 2 and fired:
                fails.append(f"{name}: N={n} nh={nh} r={r}: guard FIRED (expected dead)")
            corr = ledger_correct(g, h, nh)
            actual = ledger_actual(n, g, nh)
            if not (0 <= corr <= n):
                fails.append(f"{name}: correct ledger {corr} out of [0,{n}]")
            if not fired and actual != n:
                fails.append(f"{name}: N={n}: actual ledger {actual} != N when guard is dead")
            if r >= 2 and nh >= 1 and ledger_wrong(n, g, nh) <= corr:
                fails.append(f"{name}: wrong formula should over-count for r>=2 (nh={nh})")
            print(f"   N={n:6d} nh={nh:6d} guard={str(fired):5s} "
                  f"actual={actual:8d} correct={corr:8d} wrong={ledger_wrong(n, g, nh):10d}")

    if r == 1:
        # Legal G == H: guard can fire when the trailing block is unsealed, but the
        # fallback len*G is dimensionally correct (wrong == correct), so no defect.
        n = 2 * g
        nh = hashes_present(n, h, HASH_BLOCK_LAG)
        fired = guard_fires(n, g, nh)
        if not fired:
            fails.append(f"{name}: expected the harmless r==1 branch to fire at N={n} nh={nh}")
        if ledger_wrong(n, g, nh) != ledger_correct(g, h, nh):
            fails.append(f"{name}: r==1 fallback should be dimensionally correct")
        print(f"   [r==1] N={n} nh={nh} guard={fired} wrong={ledger_wrong(n, g, nh)} "
              f"correct={ledger_correct(g, h, nh)} (harmless: equal)")
    return fails


def check_audit_point() -> list[str]:
    """The exact point measured by the C48 audit: N=8192, G=1024, H=128, 63 hashes."""
    fails: list[str] = []
    n, g, h, nh = 8192, 1024, 128, 8192 // 128 - 1
    fired = guard_fires(n, g, nh)
    corr = ledger_correct(g, h, nh)
    print("\n## audit point (C48 GLM c1+c8)")
    print(f"   N={n} G={g} H={h} nh={nh} (one trailing H block unsealed)")
    print(f"   full_block_count=N//G={n // g}  len(block_hashes)={nh}  "
          f"guard={fired} ({n // g} > {nh} is {n // g > nh})")
    print(f"   ledger_actual={ledger_actual(n, g, nh)}  storable(correct)={corr}  "
          f"overcount={ledger_actual(n, g, nh) - corr}")
    if fired:
        fails.append("audit point: guard fired (expected dead)")
    if corr != 7168:
        fails.append(f"audit point: correct retreat {corr} != 7168")
    if ledger_actual(n, g, nh) - corr != 1024:
        fails.append("audit point: expected the latent over-count to be exactly one G block (1024)")
    print(f"   note: the guard being dead is exactly why the ledger over-counts {n - corr} "
          "tokens (the real C48-001 defect), but that is not the guard firing.")
    return fails


def check_synthetic() -> list[str]:
    """Synthetic cases proving the detector has discrimination (marked SYNTHETIC)."""
    fails: list[str] = []
    print("\n## SYNTHETIC counterexamples (not legal source geometries)")

    # (a) G % H != 0 and G > H: N=200 is G-aligned but not H-aligned.
    n, g, h, nh = 200, 100, 128, 1
    fired = guard_fires(n, g, nh)
    print(f"   (a) SYNTHETIC G=%d H=%d N=%d nh=%d : N%%G=%d, N%%H=%d, guard=%s"
          % (g, h, n, nh, n % g, n % h, fired))
    if not (n % g == 0 and n % h != 0 and fired):
        fails.append("synthetic(a): expected G%%H!=0 case to make the guard fire")

    # (b) G % H != 0 with G < H: same firing shape.
    n, g, h, nh = 6, 3, 2, 1
    fired = guard_fires(n, g, nh)
    print(f"   (b) SYNTHETIC G=%d H=%d N=%d nh=%d : guard=%s (N//G=%d > nh=%d)"
          % (g, h, n, nh, fired, n // g, nh))
    if not fired:
        fails.append("synthetic(b): expected the guard to fire when nh < N//G")

    # (c) G % H != 0: a G-aligned N is not H-aligned, so the last G block is only
    #     partially covered by full H blocks.  Even with every available hash present
    #     (nh = N//H) the guard fires.  This is the hypothetical REACHABLE
    #     construction; it is SYNTHETIC because the source assert forbids G % H != 0.
    n, g, h = 200, 100, 128
    complete = n // h  # 1
    print(f"   (c) SYNTHETIC G=%d H=%d N=%d nh=N//H=%d : N%%G=%d, N%%H=%d, guard=%s "
          "(all available hashes still fire -> G%%H!=0 would be REACHABLE)"
          % (g, h, n, complete, n % g, n % h, guard_fires(n, g, complete)))
    if not (n % g == 0 and n % h != 0 and guard_fires(n, g, complete)):
        fails.append("synthetic(c): expected G%H!=0 to make the guard fire even with all hashes")

    # (d) Empty hash list (producer invariant badly violated): guard fires, which is
    #     why the guard is not *unconditionally* dead in abstract arithmetic.
    n, g, nh = 8192, 1024, 0
    print(f"   (d) SYNTHETIC N={n} G={g} nh=0 : guard={guard_fires(n, g, nh)} "
          "-> fires only if block_hashes is empty")
    if not guard_fires(n, g, nh):
        fails.append("synthetic(d): empty hashes should make the guard fire")
    return fails


def main() -> int:
    print("====== c48-002 guard reachability test ======")
    fails: list[str] = []
    for geom in GEOMETRIES:
        fails += check_geometry(*geom)
    fails += check_audit_point()
    fails += check_synthetic()

    print("\n====== RESULT ======")
    if fails:
        print("verdict=FAILED")
        for f in fails:
            print("  -", f)
        return 1
    print("verdict=UNREACHABLE")
    print("proof=H|G is a source invariant (pool_scheduler:116-119 assert + G=lcm of "
          "multiples of H); at N%G==0, N//H=(N//G)*(G//H); with len(hashes)>=N//H-1 and "
          "G//H>=2 the guard N//G>len(hashes) is always false. G==H is the only legal "
          "firing branch and makes the fallback dimensionally correct.")
    print("synthetic=G%H!=0 / empty-hash inputs DO fire (see SYNTHETIC section) -> "
          "detector is discriminating, not vacuous")
    return 0


if __name__ == "__main__":
    sys.exit(main())
