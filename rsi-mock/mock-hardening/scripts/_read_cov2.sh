#!/bin/bash
echo "===== .coveragerc_v023 ====="; cat /mock_910b/.coveragerc_v023 2>/dev/null
echo "===== s3c_covjson.sh ====="; cat /mock_910b/s3c_covjson.sh 2>/dev/null
echo "===== cov_root dirs ====="; ls /tmp/v023_cov 2>/dev/null; echo "--- per-profile files ---"; ls /tmp/v023_cov/regress/*.json 2>/dev/null | head
echo "===== ALL_DONE? ====="; ls -la /tmp/v023_cov/ALL_DONE 2>/dev/null; tail -3 /tmp/v023_cov/driver.log 2>/dev/null
