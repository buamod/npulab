#!/bin/sh
# npulab one-line installer for macOS and Linux.
#
# Usage:
#   curl -fsSL https://raw.githubusercontent.com/buamod/npulab/main/install.sh | sh
#
# Environment overrides:
#   NPULAB_VERSION=v0.1.0        install a pinned release tag (default: latest)
#   NPULAB_INSTALL_DIR=/path     install directory (default: ~/.local/bin, or /usr/local/bin as root)
set -eu

REPO="buamod/npulab"
BIN="npulab"
VERSION="${NPULAB_VERSION:-latest}"
INSTALL_DIR="${NPULAB_INSTALL_DIR:-}"

fail() {
    printf 'error: %s\n' "$*" >&2
    exit 1
}

command -v uname >/dev/null 2>&1 || fail "uname is required"

OS_RAW="$(uname -s)"
ARCH_RAW="$(uname -m)"

case "$OS_RAW" in
    Darwin) OS="apple-darwin" ;;
    Linux) OS="unknown-linux-gnu" ;;
    *) fail "unsupported operating system: $OS_RAW (supported: macOS, Linux)" ;;
esac

case "$ARCH_RAW" in
    arm64|aarch64) CPU="aarch64" ;;
    x86_64|amd64) CPU="x86_64" ;;
    *) fail "unsupported architecture: $ARCH_RAW (supported: arm64/aarch64, x86_64/amd64)" ;;
esac

TARGET="${CPU}-${OS}"
ASSET="${BIN}-${TARGET}.tar.gz"
CHECKSUMS="${ASSET}.sha256"

if [ "$VERSION" = "latest" ]; then
    BASE_URL="https://github.com/${REPO}/releases/latest/download"
else
    BASE_URL="https://github.com/${REPO}/releases/download/${VERSION}"
fi

TMPDIR="$(mktemp -d 2>/dev/null || mktemp -d -t npulab-install)"
cleanup() {
    rm -rf "$TMPDIR"
}
trap cleanup EXIT INT TERM

download() {
    URL="$1"
    OUT="$2"
    if command -v curl >/dev/null 2>&1; then
        curl -fsSL "$URL" -o "$OUT" || fail "download failed: $URL"
    elif command -v wget >/dev/null 2>&1; then
        wget -q "$URL" -O "$OUT" || fail "download failed: $URL"
    else
        fail "curl or wget is required to download npulab"
    fi
}

printf 'Installing npulab (%s, %s)...\n' "$TARGET" "$VERSION"
download "${BASE_URL}/${ASSET}" "${TMPDIR}/${ASSET}"
download "${BASE_URL}/${CHECKSUMS}" "${TMPDIR}/${CHECKSUMS}"

if command -v shasum >/dev/null 2>&1; then
    (cd "$TMPDIR" && shasum -a 256 -c "$CHECKSUMS" >/dev/null 2>&1) || fail "checksum verification failed"
elif command -v sha256sum >/dev/null 2>&1; then
    (cd "$TMPDIR" && sha256sum -c "$CHECKSUMS" >/dev/null 2>&1) || fail "checksum verification failed"
else
    fail "shasum or sha256sum is required to verify the download"
fi

tar -xzf "${TMPDIR}/${ASSET}" -C "$TMPDIR" || fail "failed to extract ${ASSET}"

BIN_PATH=""
for candidate in "${TMPDIR}/${BIN}" "${TMPDIR}/npulab-${TARGET}/${BIN}"; do
    if [ -f "$candidate" ]; then
        BIN_PATH="$candidate"
        break
    fi
done
if [ -z "$BIN_PATH" ]; then
    BIN_PATH="$(find "$TMPDIR" -type f -name "$BIN" 2>/dev/null | head -n 1 || true)"
fi
[ -n "$BIN_PATH" ] || fail "could not find $BIN binary inside ${ASSET}"

if [ -z "$INSTALL_DIR" ]; then
    if [ "$(id -u)" -eq 0 ]; then
        INSTALL_DIR="/usr/local/bin"
    else
        INSTALL_DIR="${HOME}/.local/bin"
    fi
fi

mkdir -p "$INSTALL_DIR" 2>/dev/null || fail "cannot create install directory: $INSTALL_DIR"
[ -w "$INSTALL_DIR" ] || fail "install directory is not writable: $INSTALL_DIR (set NPULAB_INSTALL_DIR or use sudo)"

install -m 755 "$BIN_PATH" "${INSTALL_DIR}/${BIN}" || fail "failed to install $BIN to $INSTALL_DIR"
printf 'Installed %s to %s/%s\n' "$BIN" "$INSTALL_DIR" "$BIN"

case ":${PATH:-}:" in
    *":${INSTALL_DIR}:"*) ;;
    *)
        printf '\n%s is not on your PATH yet. Add this line to your shell profile:\n' "$INSTALL_DIR"
        printf '  export PATH="%s:$PATH"\n\n' "$INSTALL_DIR"
        ;;
esac

"${INSTALL_DIR}/${BIN}" --version
printf '\nNext: run `npulab guide` for the search → pull → run walkthrough.\n'
