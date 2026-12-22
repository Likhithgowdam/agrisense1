# Online database: MongoDB Atlas + Render

AgriSense keeps its field book (plots, leaf checks, expert reviews, outbreak warnings) and its sign-in users in MongoDB.

- **Online** (`MONGODB_URI` set): MongoDB Atlas. The data survives restarts and redeploys, and every phone and laptop sees the same plots and checks.
- **Offline** (no `MONGODB_URI`): the same data in a local file, `data/warehouse/agrisense_db.json`. The laptop works with no internet, as before. An older laptop install's `fieldbook.db` is copied in automatically on the first start.

The live sensor log (every 2 seconds from the Arduino) stays in the laptop's SQLite and Parquet files. It only exists where the Arduino is plugged in.

## 1. Create the Atlas cluster (free)

1. Go to https://cloud.mongodb.com and sign up (Google sign-in works).
2. **Create** a cluster: choose **M0 (Free)**, provider **AWS**, region **N. Virginia (us-east-1)**. The server runs in Virginia, so the same region keeps each database call short. Name it `agrisense` and click **Create Deployment**.
3. **Database user**: in the pop-up (or **Security > Database Access > Add New Database User**):
   - Authentication: Password
   - User name: `agrisense-app`
   - Password: 20 or more letters and numbers, no symbols. Save it somewhere safe.
   - Built-in role: **Read and write to any database**.
4. **Network access**: **Security > Network Access > Add IP Address > Allow Access from Anywhere** (`0.0.0.0/0`), then **Confirm**. A free server has no fixed address, so this is needed. The database user's password is what protects the data.
5. **Connection link**: **Database > Connect > Drivers > Python**. Copy the link. It looks like:
   `mongodb+srv://agrisense-app:<db_password>@agrisense.xxxxx.mongodb.net/?retryWrites=true&w=majority&appName=agrisense`
   - Replace `<db_password>` with the password from step 3.
   - Put the database name after `.net/`: `...mongodb.net/agrisense?retryWrites=true&w=majority&appName=agrisense`

## 2. Put the server on Render (free)

1. Sign up at https://render.com with GitHub and allow access to the repo.
2. **New > Blueprint**, pick the repo. `render.yaml` sets the free plan, Docker and the Virginia region.
3. Fill in the two values (they stay in Render, never in the code):

| Name | Value |
|---|---|
| `MONGODB_URI` | the link from step 1.5 |
| `ADMIN_PASSWORD` | a password of at least 8 characters for the admin (user name `admin`). Forgot it? Change the value here and redeploy |

Only if the Telegram workflow (n8n) should use the online server: add `BOT_KEY` with a long random value on Render, and send the same value as an `X-Bot-Key` header from the n8n HTTP nodes. Without it the bot routes stay closed online.

4. **Deploy Blueprint**. Later changes to the values: the service's **Environment** page.

If the log says `Username and password must be escaped`, the database password contains `@`, `:` or `%`. Set one with only letters and numbers.

Check it: open https://agrisense-uvoj.onrender.com/api/health. It should say `"db": "mongodb"` and show a record count.

The free plan has 512 MB of memory and sleeps after 15 minutes without visitors; the next visit takes about a minute. Open the site a few minutes before a demo.

On the first start the server creates the indexes, the admin user and the sign-in secret. A lock in the database makes sure this happens once even if two copies start together. Every later start skips it.

## 3. Signing in

Farmers don't sign in. Checking a leaf, the map, Today and the Telegram bot stay open.

These actions ask for a sign-in (the app shows a sign-in box the first time):

| Who | Can |
|---|---|
| expert or admin | review a check (confirm / correct / reject), send a message to the farmer, add or edit a plot |
| admin only | load or clear the demo villages, connect Telegram, n8n or Google Sheets, send a test alert, calibrate the soil sensor, compact the data lake, add users |

Online, sign-in is always on. On the laptop with no `ADMIN_PASSWORD`, these actions stay open as before. Set `ADMIN_PASSWORD` on the laptop too to lock them there.

- Passwords are stored as salted PBKDF2-SHA256 hashes.
- Sign-ins last 12 hours.
- After 5 wrong passwords for one user name, that name is blocked for 15 minutes.

**Add an expert** (PowerShell, after signing in as admin):

```powershell
$base = "https://agrisense-uvoj.onrender.com"
$t = (Invoke-RestMethod "$base/api/auth/login" -Method Post -ContentType "application/json" -Body '{"username":"admin","password":"YOUR-ADMIN-PASSWORD"}').token
Invoke-RestMethod "$base/api/auth/users" -Method Post -ContentType "application/json" -Headers @{Authorization="Bearer $t"} -Body '{"username":"ravi","password":"a-long-password","role":"expert"}'
```

**Load the demo villages**: on the Plots tab, tap **Demo villages** and sign in as admin.

## 4. Use Atlas from the laptop too (optional)

```powershell
$env:MONGODB_URI = "mongodb+srv://agrisense-app:...@agrisense.xxxxx.mongodb.net/agrisense?retryWrites=true&w=majority"
$env:ADMIN_PASSWORD = "the same admin password"
python server/app.py
```

Without `MONGODB_URI` the laptop uses its offline file. The two don't sync with each other: pick one as the place you work.

If the Atlas database is empty when the laptop first connects, the laptop's old `fieldbook.db` (if any) is copied into it.

## 5. Push the code to GitHub with your real email

GitHub (and hosts that deploy from it) match commits to your account by the commit email. Set it once:

```powershell
git config --global user.name "Likhith Gowda M"
git config --global user.email "the-email-on-your-github-account@example.com"
```

To keep your email private, use the no-reply address from **GitHub > Settings > Emails** instead. It looks like `12345678+Likhithgowdam@users.noreply.github.com`.

Then:

```powershell
cd "C:\Users\Likhith Gowda M\OneDrive\Desktop\LGM\agri-bigdata"
git init
git add .
git status          # check: no .env, no data/warehouse files, no *.json settings with tokens
git commit -m "AgriSense: MongoDB Atlas field book, sign-in, tests"
git branch -M main
git remote add origin https://github.com/Likhithgowdam/agrisense1.git
git push -u origin main
```

`.gitignore` already keeps out `.env` files, the local database files, settings files with tokens, and build output.

## 6. Android app

The app opens the online server by default. The address is set in one place:
`android/app/src/main/java/com/agrisense/fieldlab/Prefs.kt` → `CLOUD`.

If the server's address changes, change `CLOUD` and rebuild the APK.

To use the laptop instead, open **More > Server address** in the app and type the laptop's address, for example `192.168.1.5:8000`. **Use the online server** switches back.

## 7. Tests

```powershell
pip install -r requirements.txt pytest httpx
python -m pytest -q tests
```

The tests run on a temporary offline database. They don't touch Atlas or your local data.
