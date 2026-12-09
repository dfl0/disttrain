#!/usr/bin/env bash
set -euo pipefail

usage() {
    echo "Usage: $0 [-j JOBS] SOURCE... DESTINATION" >&2
    echo "       $0 [-j JOBS] --files-from FILE_LIST DESTINATION" >&2
    exit 2
}

jobs=1
if [[ ${1:-} == -j ]]; then
    jobs=${2:-}
    [[ $jobs =~ ^[1-9][0-9]*$ ]] || usage
    shift 2
fi

if [[ ${1:-} == --files-from ]]; then
    (($# == 3)) || usage
    cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
    files=()
    while IFS= read -r file || [[ -n "$file" ]]; do
        [[ -n "$file" ]] || continue
        [[ -e "$file" ]] || { echo "Missing file: $file" >&2; exit 1; }
        files+=("$file")
    done < "$2"
    [[ -n ${files[0]:-} ]] || { echo "$2 is empty" >&2; exit 1; }
    set -- "${files[@]}" "$3"
fi

(($# >= 2)) || usage
if [[ $jobs == 1 ]] || (($# == 2)); then
    exec scp -r -- "$@"
fi

destination=${!#}
if [[ $destination != */ ]]; then
    echo "For parallel copies, use an existing destination directory ending in /" >&2
    exit 2
fi
printf '%s\0' "${@:1:$#-1}" |
    xargs -0 -n 1 -P "$jobs" sh -c 'scp -r -- "$2" "$1"' sh "$destination"
