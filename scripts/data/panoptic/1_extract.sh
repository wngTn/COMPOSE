#!/bin/bash

# ==============================================================================
# CMU Panoptic Dataset - Processing Script
# 
# Usage: ./processData.sh [image_format]
# Example: ./processData.sh jpg
# Default format is jpg.
#
# This script iterates through all sequence folders in ./data/panoptic/
# It performs:
# 1. Extraction of .tar archives (Pose data)
# 2. Extraction of frames from .mp4 videos using ffmpeg
# ==============================================================================

# Set image format (default to jpg if not provided)
fmt=${1:-jpg}
echo "Output image format set to: $fmt"

# Define the root data directory
DATA_ROOT="./data/panoptic"

# Verify the data directory exists
if [ ! -d "$DATA_ROOT" ]; then
    echo "Error: Directory $DATA_ROOT not found."
    echo "Please run this script from the root folder containing data/panoptic."
    exit 1
fi

# Save current directory to return to it later
START_DIR=$(pwd)

# Loop through all directories inside data/panoptic
for seqDir in "$DATA_ROOT"/*; do
    if [ -d "$seqDir" ]; then
        
        sequenceName=$(basename "$seqDir")
        echo "======================================================"
        echo "Processing Sequence: $sequenceName"
        echo "======================================================"

        # Enter the sequence directory
        cd "$seqDir"

        # ---------------------------------------------------------
        # TASK 1: Extract Tar Files
        # ---------------------------------------------------------
        echo "--- Extracting Archives ---"

        # List of known tar files to look for
        tar_files=(
            "hdPose3d_stage1_coco19.tar"
        )

        for tarFile in "${tar_files[@]}"; do
            if [ -f "$tarFile" ]; then
                echo "Extracting $tarFile..."
                tar -xf "$tarFile"
            fi
        done

        # ---------------------------------------------------------
        # TASK 2: Extract Images from HD Videos
        # ---------------------------------------------------------
        echo "--- Extracting Video Frames ---"

        inputFolderName="hdVideos"
        outputFolderName="hdImgs"
        
        # Check if video folder exists
        if [ -d "$inputFolderName" ]; then
            
            # Camera panel 0 (as per your example)
            p=0

            # Loop through camera indices 0 to 30
            for c in $(seq 0 30); do
                
                # Construct filenames based on printf formatting
                # Note: 'hd_%02d_%02d.mp4' format
                videoFileName=$(printf "%s/hd_%02d_%02d.mp4" "$inputFolderName" $p $c)
                
                # Check if this specific video file exists
                if [ -f "$videoFileName" ]; then
                    
                    # Create specific output directory for this camera
                    outputSubDir=$(printf "%s/%02d_%02d" "$outputFolderName" $p $c)
                    mkdir -pv "$outputSubDir"
                    
                    # Define output filename pattern
                    # Note: %%08d escapes the % for printf, resulting in %08d for ffmpeg
                    imagePattern=$(printf "%s/%02d_%02d_%%08d.%s" "$outputSubDir" $p $c "$fmt")
                    
                    echo "Processing: $videoFileName -> $outputSubDir"
                    
                    # Run ffmpeg
                    # -q:v 1 sets high quality for jpg
                    # -n skips output if it already exists (optional, remove -n to overwrite)
                    ffmpeg -n -loglevel error -stats -i "$videoFileName" -q:v 1 -f image2 -start_number 0 "$imagePattern"
                fi
            done
        else
            echo "No 'hdVideos' folder found in $sequenceName. Skipping video extraction."
        fi

        echo "Finished processing $sequenceName"
        echo ""

        # Return to start directory for safety before next loop
        cd "$START_DIR"
    fi
done

echo "All processing complete."