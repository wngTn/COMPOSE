#!/usr/bin/env bash

set -Eeuo pipefail

# The official Drive calls the second test folder "02_lego", while the
# published dataset layout calls it "02_legoassemble".
ROOT_FOLDER_URL="https://drive.google.com/drive/folders/1JD963urzuzV_R_6FOVOtlx8UupwUuknR"
OUTPUT_DIR="${1:-./data/ego_humans}"
DOWNLOAD_DIR="${OUTPUT_DIR}/downloads"
EXTRACT="${EXTRACT:-0}"
DELETE_ARCHIVES="${DELETE_ARCHIVES:-0}"
LIST_ONLY="${LIST_ONLY:-0}"
MAX_RETRIES="${MAX_RETRIES:-3}"
RETRY_DELAY="${RETRY_DELAY:-30}"

MANIFEST_FILE="${DOWNLOAD_DIR}/test_split.tsv"
FAILED_FILE="${DOWNLOAD_DIR}/failed_downloads.tsv"

log() {
    printf '[EgoHumans] %s\n' "$*"
}

die() {
    printf '[EgoHumans] ERROR: %s\n' "$*" >&2
    exit 1
}

require_command() {
    command -v "$1" >/dev/null 2>&1 ||
        die "Required command not found: $1"
}

is_archive() {
    [[ "$1" == *.tar.gz ]]
}

require_command python3

if [[ "${EXTRACT}" == "1" ]]; then
    require_command tar
fi

[[ "${MAX_RETRIES}" =~ ^[1-9][0-9]*$ ]] ||
    die "MAX_RETRIES must be a positive integer."
[[ "${RETRY_DELAY}" =~ ^[0-9]+$ ]] ||
    die "RETRY_DELAY must be a non-negative integer."

mkdir -p "${DOWNLOAD_DIR}"
# Keep concurrent invocations from sharing a partial transfer or extraction staging directory.
exec 9>>"${DOWNLOAD_DIR}/.lock"
python3 -c 'import fcntl; fcntl.flock(9, fcntl.LOCK_EX)'

log "Checking Python dependencies..."

python3 - <<'PY'
from importlib.metadata import PackageNotFoundError, version

try:
    import gdown
    from packaging.version import Version
except ImportError as exc:
    raise SystemExit(
        "Missing Python dependency.\n"
        'Run: python3 -m pip install --upgrade "gdown>=6.0.0" packaging'
    ) from exc

try:
    installed = Version(version("gdown"))
except PackageNotFoundError:
    raise SystemExit("gdown is not installed.")

required = Version("6.0.0")

if installed < required:
    raise SystemExit(
        f"gdown >= {required} is required; installed version is {installed}"
    )

print(f"Using gdown {installed}")
PY

log "Enumerating the official EgoHumans Google Drive folder..."

ROOT_FOLDER_URL="${ROOT_FOLDER_URL}" \
MANIFEST_FILE="${MANIFEST_FILE}" \
python3 - <<'PY'
from __future__ import annotations

import os
from pathlib import PurePosixPath

import gdown

root_url = os.environ["ROOT_FOLDER_URL"]
manifest_file = os.environ["MANIFEST_FILE"]

root_aliases = {
    "01_tagging": "01_tagging",
    "02_lego": "02_legoassemble",
    "02_legoassemble": "02_legoassemble",
    "03_fencing": "03_fencing",
    "benchmark": "benchmark",
}
required_roots = (
    "01_tagging",
    "02_legoassemble",
    "03_fencing",
    "benchmark",
)

entries = gdown.download_folder(
    url=root_url,
    output=os.path.join(os.path.dirname(manifest_file), "listing"),
    quiet=True,
    skip_download=True,
    resume=True,
)

if not entries:
    raise SystemExit(
        "Google Drive returned an empty folder listing. "
        "The folder permissions or layout may have changed."
    )


def canonical_path(path: str) -> str | None:
    parts = list(PurePosixPath(path.replace("\\", "/")).parts)

    for index, part in enumerate(parts):
        canonical_root = root_aliases.get(part)
        if canonical_root is not None:
            return str(PurePosixPath(canonical_root, *parts[index + 1 :]))

    return None


selected_by_path: dict[str, str] = {}

for entry in entries:
    relative_path = canonical_path(entry.path)
    if relative_path is not None:
        selected_by_path[relative_path] = entry.id

counts = {root: 0 for root in required_roots}

for relative_path in selected_by_path:
    root = PurePosixPath(relative_path).parts[0]
    counts[root] += 1

missing = [root for root, count in counts.items() if count == 0]
if missing:
    raise SystemExit(
        "The Drive listing is incomplete; no files were found for: "
        + ", ".join(missing)
    )

for root in required_roots[:3]:
    unexpected = [
        path
        for path in selected_by_path
        if path.startswith(f"{root}/") and not path.endswith(".tar.gz")
    ]
    if unexpected:
        raise SystemExit(
            f"Expected only .tar.gz archives under {root}; found: "
            + ", ".join(unexpected)
        )

with open(manifest_file + ".tmp", "w", encoding="utf-8") as handle:
    for relative_path in sorted(
        selected_by_path,
        key=lambda path: (not path.startswith("benchmark/"), path),
    ):
        handle.write(f"{selected_by_path[relative_path]}\t{relative_path}\n")
os.replace(manifest_file + ".tmp", manifest_file)

print(f"Found {len(selected_by_path)} test-split files:")
for root in required_roots:
    print(f"  {root}: {counts[root]}")
PY

[[ -s "${MANIFEST_FILE}" ]] ||
    die "Manifest was not created or is empty."

if [[ "${LIST_ONLY}" == "1" ]]; then
    log "Matching files:"
    cat "${MANIFEST_FILE}"
    exit 0
fi

: > "${FAILED_FILE}"


download_looks_valid() {
    local path="$1"
    local relative_path="$2"
    local magic

    [[ -s "${path}" ]] || return 1

    if is_archive "${relative_path}"; then
        magic="$(od -An -tx1 -N2 "${path}" | tr -d '[:space:]')"
        [[ "${magic}" == "1f8b" ]]
        return
    fi

    ! dd if="${path}" bs=512 count=1 status=none |
        grep -aEiq '<!doctype html|<html'
}

download_in_ranges() {
    FILE_ID="$1" PARTIAL_FILE="$2" python3 - <<'PY'
from __future__ import annotations

import os
import re
from pathlib import Path

import requests

chunk_size = 256 * 1024 * 1024
min_chunk_size = 1024 * 1024
file_id = os.environ["FILE_ID"]
partial = Path(os.environ["PARTIAL_FILE"])
url = (
    "https://drive.usercontent.google.com/download"
    f"?id={file_id}&export=download&confirm=t"
)

if partial.exists() and partial.stat().st_size:
    with partial.open("rb") as handle:
        prefix = handle.read(512).lower()
    if b"<!doctype html" in prefix or b"<html" in prefix:
        partial.unlink()

start = partial.stat().st_size if partial.exists() else 0

while True:
    end = start + chunk_size - 1

    try:
        response = requests.get(
            url,
            headers={"Range": f"bytes={start}-{end}"},
            stream=True,
            timeout=(30, 300),
        )
    except requests.RequestException as exc:
        raise SystemExit(f"Range request failed at byte {start}: {exc}") from exc

    with response:
        content_range = response.headers.get("Content-Range", "")

        if response.status_code == 416:
            match = re.fullmatch(r"bytes \*/(\d+)", content_range)
            if match and start == int(match.group(1)):
                break

        if response.status_code != 206:
            if chunk_size > min_chunk_size:
                chunk_size = max(min_chunk_size, chunk_size // 2)
                print(
                    f"HTTP {response.status_code}; reducing ranges to "
                    f"{chunk_size // (1024 * 1024)} MiB",
                    flush=True,
                )
                continue
            raise SystemExit(
                f"Expected HTTP 206 at byte {start}; got "
                f"{response.status_code} ({response.headers.get('Content-Type')})"
            )

        match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", content_range)
        if match is None:
            raise SystemExit(f"Invalid Content-Range: {content_range!r}")

        response_start, response_end, total = map(int, match.groups())
        if response_start != start:
            raise SystemExit(
                f"Requested byte {start}, but server started at {response_start}"
            )

        expected = response_end - response_start + 1
        written = 0
        mode = "ab" if start else "wb"

        try:
            with partial.open(mode) as handle:
                for block in response.iter_content(chunk_size=8 * 1024 * 1024):
                    if block:
                        handle.write(block)
                        written += len(block)
        except requests.RequestException as exc:
            raise SystemExit(f"Transfer failed at byte {start + written}: {exc}") from exc

        if written != expected:
            raise SystemExit(
                f"Short response at byte {start}: expected {expected}, got {written}"
            )

    start += written
    print(f"Downloaded {start}/{total} bytes ({100 * start / total:.1f}%)", flush=True)

    if start == total:
        break
    if start > total:
        raise SystemExit(f"Downloaded {start} bytes, expected only {total}")
PY
}

download_file() {
    local file_id="$1"
    local relative_path="$2"
    local destination="$3"
    local partial="${destination}.part"
    local destination_dir
    local attempt

    destination_dir="$(dirname "${destination}")"
    mkdir -p "${destination_dir}" || return 1

    if [[ -e "${destination}" ]] &&
        ! download_looks_valid "${destination}" "${relative_path}"
    then
        log "WARNING: Discarding invalid response: ${relative_path}"
        rm -f "${destination}"
    fi

    if download_looks_valid "${destination}" "${relative_path}"; then
        log "Already downloaded: ${relative_path}"
        return 0
    fi

    for ((attempt = 1; attempt <= MAX_RETRIES; attempt++)); do
        log "Downloading (${attempt}/${MAX_RETRIES}): ${relative_path}"

        # Finite ranges avoid the HTML quota response returned by Drive for
        # some open-ended downloads and also make interruption recovery exact.
        if download_in_ranges "${file_id}" "${partial}" &&
            download_looks_valid "${partial}" "${relative_path}"
        then
            mv "${partial}" "${destination}" || return 1
            return 0
        fi

        log "Range download failed; trying gdown..."

        if python3 -m gdown "https://drive.google.com/uc?id=${file_id}" --output "${partial}" --continue
        then
            if download_looks_valid "${partial}" "${relative_path}"; then
                mv "${partial}" "${destination}" || return 1
                return 0
            fi
        fi

        log "WARNING: Download attempt failed: ${relative_path}"

        if ((attempt < MAX_RETRIES)); then
            log "Retrying in ${RETRY_DELAY} seconds..."
            sleep "${RETRY_DELAY}"
        fi
    done

    printf 'download\t%s\t%s\n' "${file_id}" "${relative_path}" >> "${FAILED_FILE}"
    return 1
}

extract_archive() {
    local file_id="$1"
    local relative_path="$2"
    local archive="$3"
    local marker="${DOWNLOAD_DIR}/${relative_path}.extracted"
    local recording="${OUTPUT_DIR}/${relative_path%.tar.gz}"
    local extracted_name="${recording##*/}"
    local staging_dir="${recording%/*}/.${extracted_name}.extracting"

    # Older downloads kept the extraction marker beside the recording.
    if [[ -d "${recording}" ]] &&
        [[ -f "${marker}" || -f "${OUTPUT_DIR}/${relative_path}.extracted" ]]
    then
        log "Already extracted: ${relative_path}"

        if [[ "${DELETE_ARCHIVES}" == "1" && -f "${archive}" ]]; then
            rm -f "${archive}"
        fi

        return 0
    fi

    if [[ -e "${recording}" || -L "${recording}" ]]; then
        log "WARNING: ${recording} exists without an extraction marker."
        printf 'extract\t-\t%s\n' "${relative_path}" >> "${FAILED_FILE}"
        return 1
    fi

    download_file "${file_id}" "${relative_path}" "${archive}" || return 1
    # Stage on the same filesystem as the recording so the final rename is atomic.
    rm -rf "${staging_dir}" || return 1
    mkdir -p "${staging_dir}" || return 1
    log "Extracting: ${relative_path}"

    if ! tar --extract --gzip --file "${archive}" --directory "${staging_dir}" --strip-components=8
    then
        log "WARNING: Extraction failed: ${relative_path}"
        rm -rf "${staging_dir}"
        printf 'extract\t-\t%s\n' "${relative_path}" >> "${FAILED_FILE}"
        return 1
    fi

    if [[ ! -d "${staging_dir}/${extracted_name}" ]]; then
        log "WARNING: Archive did not contain the expected ${extracted_name} directory."
        rm -rf "${staging_dir}"
        printf 'extract\t-\t%s\n' "${relative_path}" >> "${FAILED_FILE}"
        return 1
    fi

    # A recording is complete only when both the marker and the directory exist.
    mkdir -p "${marker%/*}" || return 1
    touch "${marker}" || return 1
    mv "${staging_dir}/${extracted_name}" "${recording}" || return 1
    rmdir "${staging_dir}" || return 1

    if [[ "${DELETE_ARCHIVES}" == "1" ]]; then
        rm -f "${archive}"
        log "Deleted archive: ${relative_path}"
    fi
}

TOTAL_FILES="$(wc -l < "${MANIFEST_FILE}" | tr -d ' ')"
CURRENT_FILE=0
FAILURE_COUNT=0

while IFS=$'\t' read -r file_id relative_path; do
    [[ -n "${file_id}" && -n "${relative_path}" ]] || continue

    CURRENT_FILE=$((CURRENT_FILE + 1))
    log "File ${CURRENT_FILE}/${TOTAL_FILES}"

    if is_archive "${relative_path}"; then
        destination="${DOWNLOAD_DIR}/${relative_path}"
        # Reuse an existing archive or partial transfer from the original flat downloader.
        old_archive="${OUTPUT_DIR}/${relative_path}"
        if [[ ! -f "${destination}" && ! -f "${destination}.part" ]] &&
            [[ -f "${old_archive}" || -f "${old_archive}.part" ]]
        then
            destination="${old_archive}"
        fi
        if [[ "${EXTRACT}" == "1" ]]; then
            extract_archive "${file_id}" "${relative_path}" "${destination}" || FAILURE_COUNT=$((FAILURE_COUNT + 1))
            continue
        fi
    else
        destination="${OUTPUT_DIR}/${relative_path}"
    fi
    download_file "${file_id}" "${relative_path}" "${destination}" || FAILURE_COUNT=$((FAILURE_COUNT + 1))
done < "${MANIFEST_FILE}"

if ((FAILURE_COUNT > 0)); then
    die "${FAILURE_COUNT} file(s) failed. See ${FAILED_FILE}; rerun the same command to resume."
fi

rm -f "${FAILED_FILE}"

if [[ "${EXTRACT}" == "1" ]]; then
    log "The complete EgoHumans test split was downloaded and extracted."
else
    log "The complete EgoHumans test split was downloaded."
    log "Set EXTRACT=1 to extract sequence archives."
fi

log "Output directory: ${OUTPUT_DIR}"
