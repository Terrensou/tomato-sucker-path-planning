#!/usr/bin/env bash
# Prepare a clean ROS environment for this workspace.
# Source this file in bash: source scripts/env.sh
# Keep active Conda prefixes before unsetting its environment variables.
_planning_conda_prefixes=()
while IFS= read -r _planning_name; do
  case "$_planning_name" in
    CONDA_PREFIX|CONDA_PREFIX_[0-9]*)
      _planning_value=${!_planning_name}
      [ -z "$_planning_value" ] || _planning_conda_prefixes+=("${_planning_value%/}")
      ;;
  esac
done < <(compgen -A variable CONDA_)
# Remove Conda paths and prefer the system executables.
_planning_new_path=/usr/bin
IFS=: read -r -a _planning_path_parts <<< "${PATH-}"
for _planning_part in "${_planning_path_parts[@]}"; do
  [ -n "$_planning_part" ] || continue
  case "${_planning_part,,}" in *conda*) continue ;; esac
  _planning_skip=false
  for _planning_prefix in "${_planning_conda_prefixes[@]}"; do
    case "$_planning_part" in "$_planning_prefix"|"$_planning_prefix"/*) _planning_skip=true; break ;; esac
  done
  "$_planning_skip" && continue
  [ "$_planning_part" = /usr/bin ] || _planning_new_path+=":$_planning_part"
done
# Clear Python and Conda settings before sourcing ROS and the built workspace.
export PATH="$_planning_new_path"
while IFS= read -r _planning_name; do unset "$_planning_name"; done < <(compgen -A variable CONDA_)
unset PYTHONPATH PYTHONHOME
_planning_workspace="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
source /opt/ros/lyrical/setup.bash
if [ -f "$_planning_workspace/ws/install/setup.bash" ]; then
  source "$_planning_workspace/ws/install/setup.bash"
fi
# Remove temporary variables from the calling shell.
unset _planning_conda_prefixes _planning_name _planning_value _planning_new_path _planning_path_parts _planning_part _planning_skip _planning_prefix _planning_workspace
