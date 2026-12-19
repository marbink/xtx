# Build tree helper (sourced, not executed) for the tools that run a second build tree (tools/perf_gate.sh --tree,
# tools/trace_gate.sh --tree / --ref-tree, tools/ab_compare.sh). A build tree is a checkout of xtx (for example a git
# worktree under out/) with its own build: DIR/target/release/xtx and DIR/kernels/*.hsaco. The process runs in DIR's dev
# container with DIR as working directory (DIR/run.sh mounts DIR at /w), because the kernels are loaded relative to the
# working directory. The container sees only DIR: symbolic links that point outside DIR do not resolve there.
#   tree_prep DIR BIN [FILE...]   check DIR/BIN and DIR/kernels; give DIR what it needs to run here:
#                                 - DIR/run.sh (must exist: it is part of the checkout)
#                                 - DIR/tools/env.local.sh: a copy of this repository's file when DIR has none (machine-local
#                                   settings: image, models directory)
#                                 - DIR/rust-home: a link to this repository's rust-home when missing (only a mount source)
#                                 - each FILE (path relative to the repository root, for example the token file): a real copy
#                                   in DIR when missing; it must be identical to this repository's file
#                                 returns 2 (with a message) when the tree cannot run
tree_prep() {
  local dir=$1 bin=$2 here; shift 2
  here=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
  [ -d "$dir" ] || { echo "no build tree $dir" >&2; return 2; }
  [ -x "$dir/$bin" ] || { echo "no binary $dir/$bin (build the tree first: (cd $dir && ./build.sh))" >&2; return 2; }
  ls "$dir"/kernels/*.hsaco > /dev/null 2>&1 || { echo "no kernels in $dir/kernels (build the tree first)" >&2; return 2; }
  [ -x "$dir/run.sh" ] || { echo "no $dir/run.sh" >&2; return 2; }
  [ "$(realpath "$dir")" = "$here" ] && return 0
  if [ ! -f "$dir/tools/env.local.sh" ] && [ -f "$here/tools/env.local.sh" ]; then
    cp "$here/tools/env.local.sh" "$dir/tools/env.local.sh" && echo "copied tools/env.local.sh into $dir"
  fi
  [ -e "$dir/rust-home" ] || { ln -s "$here/rust-home" "$dir/rust-home" && echo "linked $dir/rust-home"; }
  local f
  for f in "$@"; do
    if [ ! -f "$dir/$f" ]; then mkdir -p "$(dirname "$dir/$f")" && cp "$here/$f" "$dir/$f" && echo "copied $f into $dir (real copy)"; fi
    cmp -s "$here/$f" "$dir/$f" || { echo "$dir/$f differs from $here/$f" >&2; return 2; }
  done
}
# short identity of a tree's build: git revision (+dirty when src or kernels differ from it) and the binary md5
tree_id() { echo "$(git -C "$1" rev-parse --short HEAD 2>/dev/null || echo unknown)$(git -C "$1" diff --quiet HEAD -- src kernels 2>/dev/null || echo +dirty) bin $(md5sum "$1/$2" 2>/dev/null | cut -c1-12)"; }
