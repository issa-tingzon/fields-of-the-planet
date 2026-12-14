#!/bin/bash

base_s3="s3://us-west-2.opendata.source.coop/kerner-lab/fields-of-the-world"
base_local="data/ftw"

mkdir -p "$base_local"

# Get all country directories from the bucket
aws s3 ls "$base_s3/" --no-sign-request \
    | awk '$1 == "PRE" {gsub("/", "", $2); print $2}' \
    | while read -r country; do

        local_dir="$base_local/$country"
        s3_path="$base_s3/$country/"

        if [ -d "$local_dir" ]; then
            echo "Skipping $country — folder already exists."
        else
            echo "Downloading $country..."
            mkdir -p "$local_dir"
            aws s3 sync "$s3_path" "$local_dir/" --no-sign-request
        fi
    done