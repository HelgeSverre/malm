#!/bin/bash
# Compare two frozen release directories, each containing malm and
# malm.metallib. Run from the repo root with the model already downloaded.
set -euo pipefail

if (( $# < 2 || $# > 3 )) || [[ ! ${3:-512} =~ ^(512|2083|4096)$ ]]; then
    echo "Usage: $0 BASELINE_DIR CANDIDATE_DIR [512|2083|4096]" >&2
    exit 2
fi
shards=("$PWD"/models/Qwen4-35B-A3B/UD-IQ4_XS/*.gguf)
[[ ${#shards[@]} == 2 && -f ${shards[0]} && -f ${shards[1]} ]] || {
    echo "Expected both UD-IQ4_XS model shards" >&2
    exit 1
}
mkdir -p probes
out=$(mktemp -d "$PWD/probes/qsa.XXXXXX")
echo "Saving logs to $out"
for version in base new; do
    if [[ $version == base ]]; then src=$1; else src=$2; fi
    mkdir -p "$out/$version/target"
    if [[ -x "$src/malm" ]]; then
        bin="$src/malm"
    else
        bin="$src/malm-release"
    fi
    cp "$bin" "$out/$version/malm"
    cp "$src/malm.metallib" "$out/$version/"
    cp "$src/malm.metallib" "$out/$version/target/"
    shasum -a 256 "$out/$version"/malm*
done

for count in 512 2083 4096; do
    if [[ ${3:-$count} != "$count" ]]; then continue; fi
    if [[ $count == 4096 ]]; then
        prompt=$(perl -e 'print " The quick brown fox jumps over the lazy dog." x 409, " The quick brown fox jumps over"')
    else
        prompt=$(perl -e 'print " a" x ($ARGV[0]-5)' "$count")" The capital of Norway is"
    fi
    for round in 0 1 2 3 4 5; do
        order=(base new)
        if ((round % 2)); then order=(new base); fi
        for version in "${order[@]}"; do
            prefix="$out/$version/pp$count-ab$round"
            (
                cd "$out/$version"
                MALM_GPU_TIME=1 /usr/bin/time -l ./malm generate "${shards[@]}" "$prompt" 256
            ) > "$prefix.txt" 2> "$prefix.log"
            if ! grep -Fq "prefill=${count}tok" "$prefix.txt" || grep -Eiq 'failed|error|Insufficient' "$prefix.log"; then
                echo "Invalid run, see $prefix.log" >&2
                exit 1
            fi
            printf '%s round=%d ' "$version" "$round"
            grep -F '[malm] ' "$prefix.txt"
            sed '/^\[malm\]/d' "$prefix.txt" > "$prefix.output"
        done
        cmp "$out/base/pp$count-ab$round.output" "$out/new/pp$count-ab$round.output"
    done
    for version in base new; do
        printf '%s prompt=%s ' "$version" "$count"
        perl -ne '
            if (/^\[malm\].*prefill=(\d+)tok \((\d+)ms.*decode=(\d+)tok \((\d+)ms/) {
                push @pre, $2;
                push @dec, 1000 * $3 / $4;
            }
            END {
                die "Expected five timed runs" unless @pre == 5;
                @pre = sort { $a <=> $b } @pre;
                @dec = sort { $a <=> $b } @dec;
                printf "median prefill=%d ms [%d, %d], decode=%.2f tok/s [%.2f, %.2f]\n",
                    @pre[2,0,4], @dec[2,0,4];
            }
        ' "$out/$version/pp$count"-ab[1-5].txt
    done
done
