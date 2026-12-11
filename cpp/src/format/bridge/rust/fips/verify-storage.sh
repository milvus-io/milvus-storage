#!/usr/bin/env bash
set -euo pipefail

nm_tool=$1
storage=$2

"$nm_tool" --format=posix "$storage" | awk '
    $1 ~ /^milvus_storage_fips_/ {
        if ($2 !~ /^[bdrst]$/) {
            print "Expected private AWS-LC FIPS symbol: " $1
            bad = 1
        }
        if ($2 == "t") {
            local_symbols[$1] = 1
        }
    }
    $1 == "awslc_version_string" {
        print "Found unprefixed AWS-LC version symbol: " $1
        bad = 1
    }
    END {
        if (!local_symbols["milvus_storage_fips_FIPS_mode"] ||
            !local_symbols["milvus_storage_fips_awslc_version_string"]) {
            print "Expected local AWS-LC FIPS symbols are missing"
            bad = 1
        }
        exit bad
    }
'
