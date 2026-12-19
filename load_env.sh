# Sourced by run_ava256_pipeline.sh and the run_*.sh scripts: exports every KEY=VALUE in
# this directory's .env (see .env.example) that isn't already set in the environment, so a
# variable set in the shell still overrides the file.
_ava256_env_file="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/.env"
if [ -f "$_ava256_env_file" ]; then
    while IFS= read -r _line || [ -n "$_line" ]; do
        case "$_line" in ''|'#'*) continue ;; esac
        _key="${_line%%=*}"
        _value="${_line#*=}"
        _value="${_value%\"}"; _value="${_value#\"}"
        if [ -z "${!_key+x}" ]; then
            export "$_key=$_value"
        fi
    done < "$_ava256_env_file"
fi
unset _ava256_env_file _line _key _value
