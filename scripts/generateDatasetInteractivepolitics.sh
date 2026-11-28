module use /uufs/chpc.utah.edu/common/home/u1645697/my-python-modules
module load gcc/13.4.0 python/3.14.5
module load fall2026indpstdy

trap 'kill $(jobs -p) 2>/dev/null; wait' EXIT

mlflow server > mlflowpolitics.log 2>&1 &

python "humanual_datasets/persona_prompt.py"

bash vllm.sh > vllmpolitics.log 2>&1 &

ready=0
for _ in {1..900}; do
    if curl --fail --silent --show-error --max-time 5 \
        http://localhost:8800/v1/models >/dev/null 2>&1; then
        ready=1
        break
    fi
    sleep 1
done

if (( ! ready )); then
    echo "vLLM did not become ready. See vllm.log" >&2
    tail -n 80 vllm.log >&2
    exit 1
fi

python -m humanual_datasets.process_raw \
  --dataset_name humanual_politics \
  --splits train \
  --pull_from_hub snap-stanford/humanual-politics \
  --save_dir /scratch/general/vast/u1645697/data/humanual-politics-reprocessed-128 \
  --cache_dir /scratch/general/vast/u1645697/data/cache/humanual-politics-128 \
  --resume_from_cache \
  --llm_model hosted_vllm/RedHatAI/gemma-4-31B-it-NVFP4 \
  --llm_api_base http://localhost:8800/v1 \
  --persona_history_length 20 \
  --partition_by post \
  --max_concurrent_users 2