module use /uufs/chpc.utah.edu/common/home/u1645697/my-python-modules
module load gcc/13.4.0 python/3.14.5
module load fall2026indpstdy

trap 'kill $(jobs -p) 2>/dev/null; wait' EXIT

mlflow server > mlflowmistakes.log 2>&1 &

bash vllm.sh > vllmmistakes.log 2>&1 &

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

python -m mistakes_datasets.corrections_raw \
    --data_dirname /scratch/general/vast/u1645697/data_mistakes/corrections \
    --raw_datasets hitom:/scratch/general/vast/u1645697/data_mistakes/raw/hitom/0000.parquet:answer:bot_answer:prompt "lifechoices:/scratch/general/vast/u1645697/data_mistakes/raw/lifechoices/0000.parquet:Character's Choice:answer:prompt" mistakes:/scratch/general/vast/u1645697/data_mistakes/raw/mistakes/0000.parquet:CorrectAnswer:TargetOption:raw_prompt \
    --llm_model hosted_vllm/RedHatAI/gemma-4-31B-it-NVFP4 \
    --llm_api_base http://localhost:8800/v1 \
    --max_concurrent_threads 2
