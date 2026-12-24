# Deploying the API to Render

This guide puts the API on the internet for free with [Render](https://render.com). Render reads
[`render.yaml`](../render.yaml), builds the [`Dockerfile`](../Dockerfile) from this repository and
gives the service a public address.

Everything here happens **in the browser**. You do not need Docker or a cloud tool on your computer.
Plan about 20 minutes, most of it waiting for the build.

| Step | Where | What |
|---|---|---|
| 1 | GitHub | Check that the Docker image works |
| 2 | Render | Create an account and connect the repository |
| 3 | Render | Create the service |
| 4 | Browser, terminal | Test the service |
| 5 | Browser, VS Code | Save screenshots for the README |
| 6 | Render | Delete the service after the peer reviews (11 January 2027) |

**What the free plan gives** ([Render docs](https://render.com/docs/free), checked on 24 December 2026):
512 MB of memory, 0.1 CPU and 750 hours per month. After 15 minutes without traffic the service falls
asleep, and the next request takes about a minute.

---

## Step 1. Check the Docker image on GitHub

Every push that changes the service starts an automatic test: GitHub builds the image, runs it with the
memory and CPU of the free plan, and sends two tasting notes to it.

1. Open the repository on GitHub and go to the **Actions** tab.
2. Click the newest run of **Docker test**.
3. A **green tick** means that the image works. To see the answers of the API, open the job `docker` and
   the step *Send the example tasting notes*.

If it is red, do not continue. Open the step with the red cross, because its log says what went wrong.

## Step 2. Create a Render account

1. Go to <https://dashboard.render.com/register> and choose **GitHub** as the way to sign up.
   This connects the two accounts at the same time.
2. Confirm your e-mail address if Render asks for it.
3. **Do not add a payment card.** Without a card, Render pauses the service when a free limit is used up,
   instead of charging you.

## Step 3. Create the service

1. In the [Render Dashboard](https://dashboard.render.com) click **New > Blueprint**.
   (A blueprint is Render's name for a `render.yaml` file.)
2. Find this repository in the list and click **Connect**.

   *The repository is not on the list?* Open <https://github.com/apps/render/installations/new>, choose your
   account, and under **Repository access** select only this repository. Then go back to Render and reload the page.
3. Enter a name for the blueprint, for example `wine-critic`, and keep the branch `main`.
4. Render shows what it will create: one web service, `california-wine-critic`.
   **Check that the plan is Free.**
5. Click **Deploy Blueprint**.
6. Open the new service and look at its log. The first build takes a few minutes. When the service is
   marked as **Live**, copy its address from the top of the page. It looks like this:

   ```
   https://california-wine-critic.onrender.com
   ```

   Render may add some letters to the name if it is already taken. In the steps below, always use **your** address.

<details>
<summary>Plan B: create the service by hand (if the blueprint does not work, or Render asks for a card)</summary>

1. Click **New > Web Service** and connect the repository.
2. Fill in the form:

   | Field | Value |
   |---|---|
   | Name | `california-wine-critic` |
   | Language | Docker |
   | Branch | `main` |
   | Region | Frankfurt (EU Central) |
   | Instance type | **Free** |
   | Health check path (under *Advanced*) | `/health` |

3. Leave the environment variables empty. Render sets `PORT` itself, and the container uses it.
4. Create the service and continue with point 6 above.

</details>

## Step 4. Test the service

**In the browser**

1. Open `https://YOUR-ADDRESS/health`. You should see `{"status":"ok"}`.
   If the service was asleep, wait about a minute.
2. Open `https://YOUR-ADDRESS/docs`, click **POST /predict**, then **Try it out** and **Execute**.
   An example note is already filled in. The answer should have about 96 points.

**With the test script**, in the VS Code terminal:

```bash
uv run python test.py https://YOUR-ADDRESS/predict
```

The address must end with `/predict`. The "gorgeous" note should get a clearly higher score than the "watery" one.

<details>
<summary>Windows blocks <code>uv run</code> ("os error 4551")</summary>

Smart App Control sometimes blocks the Python launcher in `.venv`. The Python installed by uv works, so
in PowerShell, in the project folder, run:

```powershell
$env:PYTHONPATH = "$PWD\.venv\Lib\site-packages"
& "$env:APPDATA\uv\python\cpython-3.12-windows-x86_64-none\python.exe" test.py https://YOUR-ADDRESS/predict
```

</details>

## Step 5. Save the evidence

A free service may be asleep, or already deleted, when somebody reads the project later. So we keep screenshots.
On Windows press `Win + Shift + S`, select the area and save the picture in the folder `images/`:

| File | What it should show |
|---|---|
| `images/deploy_test_py.png` | The terminal with the command, the public address and the answers of `test.py` |
| `images/deploy_docs.png` | The page `/docs` with the address bar and an answer of `/predict` |

Check that the pictures do not show anything private, such as your e-mail address.

Then add the public address and both pictures to the main `README.md`, commit and push.

## Step 6. Delete the service

Do this **after the peer reviews, on or after 11 January 2027**. Before that date reviewers may want to test the API.

1. Open the blueprint in Render, go to its **Settings** and set **Auto Sync** to **No**.
   Otherwise Render creates the service again at the next sync.
2. Open the service `california-wine-critic`, go to **Settings** and scroll to the bottom. Delete the service there,
   or suspend it if you may need it again.
3. Optional: remove Render's access to GitHub at <https://github.com/settings/installations>.

---

## Deploying a new version

Automatic deployment is switched off, so that a change in the README does not start a new build.
To publish a new version, push it to `main`, open the service in Render and click **Manual Deploy**.

## When something does not work

| Problem | Reason and solution |
|---|---|
| The first request takes a minute or ends with an error 502 or 503 | The service is waking up. Wait a minute and try again. |
| `test.py` prints `405` or `404` | The address does not end with `/predict`. |
| Answer `422` | The note is shorter than 20 characters, or the price is outside 1–5,000 USD. The answer says which. |
| The build fails in Render, but the test on GitHub is green | Try **Manual Deploy** again, and check that the branch is `main`. |
| *No open ports detected* | The container must listen on `$PORT`. The `Dockerfile` does this, so check that no *Docker Command* is set in the service settings. |
| The service was suspended | A free limit is used up. It starts again next month. See *Billing* in the dashboard. |

## Running the same container on your own computer

With [Docker](https://docs.docker.com/get-docker/) installed:

```bash
docker build -t wine-critic .
docker run -it --rm -p 9696:9696 wine-critic
```

Then open <http://localhost:9696/docs>, or run `uv run python test.py` in a second terminal.
