# OWNERSHIP

- probe: `cpu_block_free_batch` (real BlockPool.free_blocks)
- owned: ['blk1']
- changed: ['blk1']
- assert_only(owned): PASS (only owned slot changed)
- sensitivity control (free owned+neighbour): RED as required
