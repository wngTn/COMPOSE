#!/usr/bin/env bash
# Download the Panoptic test sequences. Pass --snu-endpoint to use the SNU mirror.

sequences=(
    "160906_pizza1" # Test
    "160422_haggling1" # Test
    "160906_ian5" # Test
    "160906_band4" # Test
    # "160422_ultimatum1" # Train
    # "160224_haggling1"  # Train
    # "160226_haggling1"  # Train
    # "161202_haggling1"  # Train
    # "160906_ian1"       # Train
    # "160906_ian2"       # Train
    # "160906_ian3"       # Train
    # "160906_band1"      # Train
    # "160906_band2"      # Train
    # "160906_band3"      # Train
)

# CMU0 camera nodes on panel 0.
nodes=(3 6 12 13 23)
# nodes=(1 2 3 4 6 7 10 12 13 16 18 19 22 23 30) # all 15 HD cameras

endpoint="http://domedb.perception.cs.cmu.edu"
for arg in "$@"; do
    if [[ "$arg" == "--snu-endpoint" ]]; then
        endpoint="http://vcl.snu.ac.kr/panoptic"
    fi
done

if command -v wget >/dev/null 2>&1; then
    downloader=(wget -c -O)
elif command -v curl >/dev/null 2>&1; then
    downloader=(curl --fail -C - -o)
else
    echo "Install wget or curl to download Panoptic." >&2
    exit 1
fi

download() {
    local output=$1 url=$2
    echo "Downloading $output"
    if [[ -s "$output" ]]; then
        # Older downloads may have been interrupted while writing the final path.
        "${downloader[@]}" "$output" "$url"
    else
        "${downloader[@]}" "$output.part" "$url" && mv -- "$output.part" "$output"
    fi
}

status=0
for sequence in "${sequences[@]}"; do
    target="./data/panoptic/$sequence"
    if ! mkdir -p "$target/hdVideos"; then
        status=1
        continue
    fi
    url="$endpoint/webdata/dataset/$sequence"
    for node in "${nodes[@]}"; do
        printf -v video 'hd_00_%02d.mp4' "$node"
        download "$target/hdVideos/$video" "$url/videos/hd_shared_crf20/$video" || status=1
    done

    calibration="calibration_${sequence}.json"
    download "$target/$calibration" "$url/$calibration" || status=1
    archive="hdPose3d_stage1_coco19.tar"
    if [[ ! -s "$target/$archive" ]]; then
        download "$target/$archive" "$url/$archive" || status=1
    fi
done
exit "$status"
