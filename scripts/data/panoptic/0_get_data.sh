#!/bin/bash

# This script downloads specific sequences automatically.
# ./getData.sh [--snu-endpoint]

# ---------------------------------------------------------
# Define the list of sequences to download
# ---------------------------------------------------------
# Default: the 4 test sequences covered by the bundled detections
# (data/detections/panoptic_test.pkl). Uncomment the train sequences for the full set.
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

# ---------------------------------------------------------
# Define the list of cameras to download
# ---------------------------------------------------------

# The pipeline's default CMU0 preset uses these 5 HD cameras (panel 0, nodes below),
# read as hdImgs/00_03 … 00_23. Change this list to download other cameras.
nodes=(3 6 12 13 23) # Default 5 cameras (CMU0)
# nodes=(1 2 3 4 6 7 10 12 13 16 18 19 22 23 30) # all 15 HD cameras

endpoint="http://domedb.perception.cs.cmu.edu"

# Handle optional endpoint argument
while [[ -n "$1" ]]; do
  case "$1" in
    --snu-endpoint)
      endpoint="http://vcl.snu.ac.kr/panoptic"
      ;;
    -*)
      # Ignore other flags
      ;;
    *)
  esac
  shift
done

# Select wget or curl
if command -v wget >/dev/null 2>&1; then 
    WGET="wget -c"
    mO="-O"
elif command -v curl >/dev/null 2>&1; then
    WGET="curl -C -" 
    mO="-o"
else
    echo "This script requires wget or curl to download files."
    echo "Aborting."
    exit 1;
fi

# Save the starting directory so we can return to it after each sequence
START_DIR=$(pwd)

echo "Downloading ${#sequences[@]} sequence(s) x ${#nodes[@]} HD camera(s) of CMU Panoptic."
echo "This is large (several GB of HD video per sequence) and slow; extraction (1_extract.sh) needs ffmpeg."

# ---------------------------------------------------------
# CHANGE 2: Loop through the sequence list
# ---------------------------------------------------------
for datasetName in "${sequences[@]}"
do
    echo "======================================================"
    echo "Processing sequence: $datasetName"
    echo "======================================================"

    # Ensure we are in the root folder before creating target paths
    cd "$START_DIR"

    targetDir="./data/panoptic/$datasetName"
    echo "Downloading data to $targetDir"

    mkdir -p "$targetDir"
    cd "$targetDir"

    #####################
    # Download hd videos
    #####################
    mkdir -p hdVideos
    panel=0

    # Loop through the array of nodes
    for node in "${nodes[@]}"
    do
      # Format camera index to two digits (e.g. 1 -> 01)
      fileName=$(printf "hd_%02d_%02d.mp4" ${panel} ${node})
      
      echo "[$datasetName] Downloading $fileName..."
      
      # Download and delete if the file is blank/failed
      cmd=$(printf "$WGET $mO hdVideos/$fileName $endpoint/webdata/dataset/$datasetName/videos/hd_shared_crf20/$fileName || rm -v hdVideos/$fileName")
      eval $cmd
    done

    #####################
    # Download calibration
    #####################
    echo "[$datasetName] Downloading calibration data..."
    $WGET $mO calibration_${datasetName}.json $endpoint/webdata/dataset/$datasetName/calibration_${datasetName}.json || rm -v calibration_${datasetName}.json

    #####################
    # Download 3D Pose
    #####################
    # 3D Body Keypoint (Coco19 keypoint definition)
    if [ ! -f hdPose3d_stage1_coco19.tar ]; then
        echo "[$datasetName] Downloading 3D Pose (Coco19)..."
        $WGET $mO hdPose3d_stage1_coco19.tar  $endpoint/webdata/dataset/$datasetName/hdPose3d_stage1_coco19.tar || rm -v hdPose3d_stage1_coco19.tar 
    fi

    echo "Finished $datasetName"
    echo ""
done

echo "All sequences processed."