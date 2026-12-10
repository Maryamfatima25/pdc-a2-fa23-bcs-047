#!/bin/bash
# Paste into Jenkins > Build Steps > Execute shell
set -euo pipefail
KU=maryamasim05
DU=maryam05
APP_URL=http://localhost:8001
IMAGE=$DU/fa23-bcs-047-food101

BATCH=$(git diff --name-only --diff-filter=AM HEAD~1 HEAD -- data/ | grep '\.csv$' | tail -n1 || true)
if [ -z "$BATCH" ]; then echo "no new batch, stopping"; exit 0; fi
NAME=$(basename "$BATCH"); MD5=$(md5sum "$BATCH" | cut -d' ' -f1)

# 1. upload batch
rm -rf out model && mkdir -p out/batch out/kernel out/result out/ckpt model
cp "$BATCH" out/batch/
echo "{\"id\":\"$KU/fa23-bcs-047-batches\",\"title\":\"fa23-bcs-047-batches\",\"licenses\":[{\"name\":\"CC0-1.0\"}]}" > out/batch/dataset-metadata.json
kaggle datasets version -p out/batch -m "build $BUILD_NUMBER"
sleep 60
timeout 600 bash -c "until kaggle datasets status $KU/fa23-bcs-047-batches | grep -qi ready; do sleep 15; done"

# 2. start training
cp kaggle/* out/kernel/
sed -i "s/^EXPECTED_BATCH, EXPECTED_MD5 = .*/EXPECTED_BATCH, EXPECTED_MD5 = \"$NAME\", \"$MD5\"/" out/kernel/train.py
kaggle kernels push -p out/kernel --accelerator NvidiaTeslaT4

# 3. poll (40 min)
END=$((SECONDS+2400))
while true; do
  sleep 60
  S=$(kaggle kernels status $KU/fa23-bcs-047-train || true); echo "$S"
  if echo "$S" | grep -qi complete; then break; fi
  if echo "$S" | grep -qiE 'error|cancel'; then echo "training failed"; exit 1; fi
  if [ $SECONDS -gt $END ]; then echo "timeout"; exit 1; fi
done

# 4. download
kaggle kernels output $KU/fa23-bcs-047-train -p out/result
cp out/result/model.pt out/result/metrics.json model/
sed -i "s/build-0/build-$BUILD_NUMBER/" model/metrics.json

# gate
NEW=$(python3 -c 'import json;print(json.load(open("model/metrics.json"))["accuracy"])')
OLD=$(curl -sf --max-time 20 $APP_URL/accuracy | python3 -c 'import sys,json;print(json.load(sys.stdin)["accuracy"])' || echo 0)
echo "new=$NEW old=$OLD"
if ! python3 -c "import sys;sys.exit(0 if $NEW > $OLD else 1)"; then echo "model rejected"; exit 0; fi

echo "$DOCKER_TOKEN" | docker login -u $DU --password-stdin
docker build -t $IMAGE:latest -t $IMAGE:build-$BUILD_NUMBER .
docker push $IMAGE:build-$BUILD_NUMBER
docker push $IMAGE:latest
cp model/model.pt out/ckpt/
echo "{\"id\":\"$KU/fa23-bcs-047-ckpt\",\"title\":\"fa23-bcs-047-ckpt\",\"licenses\":[{\"name\":\"CC0-1.0\"}]}" > out/ckpt/dataset-metadata.json
kaggle datasets version -p out/ckpt -m "build $BUILD_NUMBER"
docker rm -f food101 || true
docker run -d --name food101 --restart always -p 8001:8000 $IMAGE:build-$BUILD_NUMBER
echo "model deployed"
