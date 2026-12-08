#!/usr/bin/env bash
# Extract Panoptic ground truth and HD frames. Usage: bash scripts/data/panoptic/1_extract.sh [jpg|png]

format=${1:-jpg}
data_root=./data/panoptic
if [[ ! -d "$data_root" ]]; then
    echo "Missing $data_root. Run this script from the repository root after downloading Panoptic." >&2
    exit 1
fi

status=0
for sequence_dir in "$data_root"/*; do
    [[ -d "$sequence_dir" ]] || continue
    echo "Extracting ${sequence_dir##*/}"

    archive="$sequence_dir/hdPose3d_stage1_coco19.tar"
    if [[ -f "$archive" ]]; then
        tar -xf "$archive" -C "$sequence_dir" || status=1
    fi

    for camera in 00_{00..30}; do
        video="$sequence_dir/hdVideos/hd_${camera}.mp4"
        [[ -f "$video" ]] || continue
        frames="$sequence_dir/hdImgs/$camera"
        if ! mkdir -p "$frames"; then
            status=1
            continue
        fi
        ffmpeg -n -loglevel error -stats -i "$video" -q:v 1 -f image2 -start_number 0 \
            "$frames/${camera}_%08d.${format}" || status=1
    done
done
exit "$status"
