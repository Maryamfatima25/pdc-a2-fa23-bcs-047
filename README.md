# PDC Assignment 2: Food-101 (FA23-BCS-047)
Do the steps in order. Replace MaryamAsim05 and Maryam05 everywhere:
`sed -i 's/MaryamAsim05/yourname/g; s/Maryam05/yourname/g' kaggle/kernel-metadata.json jenkins_build.sh`

## 1. Accounts
- Kaggle: verify your phone, create an API token (Settings > API).
- Docker Hub: public repo `fa23-bcs-047-food101`, plus a Read/Write access token.
- GitHub: repo `pdc-a2-fa23-bcs-047`, add qasimalik@gmail.com as collaborator, push these files.

## 2. First training (on your laptop)
    pip install -U kaggle
    export KAGGLE_API_TOKEN=your_token
    for n in batches ckpt; do
      mkdir -p /tmp/$n; echo placeholder > /tmp/$n/readme.txt
      echo "{\"id\":\"MaryamAsim05/fa23-bcs-047-$n\",\"title\":\"fa23-bcs-047-$n\",\"licenses\":[{\"name\":\"CC0-1.0\"}]}" > /tmp/$n/dataset-metadata.json
      kaggle datasets create -p /tmp/$n
    done
    kaggle kernels push -p kaggle/ --accelerator NvidiaTeslaT4
(Type your Kaggle name instead of MaryamAsim05 above.) Wait for completion, then:

    kaggle kernels output MaryamAsim05/fa23-bcs-047-train -p model/
Check metrics.json: accuracy >= 0.70, gpus 2, train_minutes 30-90.
Save the log: the BENCHMARK line goes in your report.
Then upload the checkpoint:

    cp model/model.pt /tmp/ckpt/
    kaggle datasets version -p /tmp/ckpt -m first

## 3. VM (AWS EC2)
Ubuntu, t3.medium (4 GB), 30 GB disk, Elastic IP. Open ports 22, 80, 8080.
This can cost money, so check your credits.
Install Docker, Java and Jenkins (follow jenkins.io "Linux" install page), then:

    sudo apt install -y docker.io git curl python3-pip
    sudo pip install --break-system-packages kaggle
    sudo usermod -aG docker jenkins && sudo systemctl restart jenkins

## 4. First deploy (on the VM)
Clone the repo, copy `model/` into it (scp), then:

    sudo docker login -u Maryam05
    I=Maryam05/fa23-bcs-047-food101
    sudo docker build -t $I:latest -t $I:build-0 .
    sudo docker push $I:build-0 && sudo docker push $I:latest
    sudo docker run -d --name food101 --restart always -p 80:8000 $I:build-0
    curl localhost/accuracy

## 5. Jenkins
- Credentials > Secret text: your Kaggle token and Docker Hub token.
- New Freestyle project. Git: your repo URL, branch `*/main` (add a credential if the repo is private).
- Trigger: "GitHub hook trigger for GITScm polling".
- Environment > Use secret text: bind KAGGLE_API_TOKEN and DOCKER_TOKEN.
- Execute shell: paste jenkins_build.sh. Run one manual build to register the repo.
- Security > Authorization: "Logged-in users can do anything" + allow anonymous read.
- GitHub > Settings > Webhooks: `http://VM_IP:8080/github-webhook/`

## 6. Test the loop
In a Kaggle notebook with Food-101 attached, run split.py with your config, then:

    import random, csv
    rows = random.sample(open("train.txt").read().split(), 1000)
    w = csv.writer(open("test_batch.csv", "w")); w.writerow(["image_id", "label"])
    w.writerows([r, r.split("/")[0]] for r in rows)
Push it as `data/test_batch.csv` in its own commit. The log must end in "model deployed" or "model rejected".
Pushes by the grader use the same path.

## 7. Report (PDF, max 6 pages, 8+ screenshots), named FA23-BCS-047.pdf
- Architecture: GitHub push > webhook > Jenkins > Kaggle dataset > T4 x2 training > gate > Docker Hub > EC2 container.
- Jenkins: SCM, trigger, build step, shell script.
- Dockerfile: Dockerfile and kernel-metadata.json.
- Console log: one complete build.
- Speedup: first training vs retrain time; 1-GPU vs 2-GPU epoch time; speedup = T1/T2.
Screenshot ideas: Kaggle GPU log, benchmark line, Docker Hub tags, /accuracy, /predict, webhook delivery, Jenkins job, console.

Submit the Google form, and keep Jenkins and the app running until grading ends.
