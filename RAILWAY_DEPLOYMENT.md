# 🚀 Railway Deployment Guide

## Deepfake Detection Web App - Cloud Deployment

This guide will help you deploy the deepfake detection app to Railway.

---

## 📋 Prerequisites

1. **GitHub Account** - [Sign up here](https://github.com)
2. **Railway Account** - [Sign up with GitHub](https://railway.app)
3. **Git installed** - [Download Git](https://git-scm.com)
4. **Code pushed to GitHub**

---

## 🔧 Step-by-Step Deployment

### **Step 1: Initialize Git Repository**

```bash
cd c:\Users\Admin\Downloads\deep_fake\deepfake-detection

# Initialize git
git init
git add .
git commit -m "Initial commit: Deepfake detection web app"
```

### **Step 2: Create GitHub Repository**

1. Go to [github.com/new](https://github.com/new)
2. Create repository: `deepfake-detection`
3. Copy the repository URL

### **Step 3: Push to GitHub**

```bash
git remote add origin https://github.com/YOUR_USERNAME/deepfake-detection.git
git branch -M main
git push -u origin main
```

### **Step 4: Deploy to Railway**

1. Go to [railway.app](https://railway.app)
2. Click **"New Project"**
3. Select **"Deploy from GitHub repo"**
4. Authorize Railway to access GitHub
5. Select your `deepfake-detection` repository
6. Click **"Deploy"**

### **Step 5: Add Environment Variables**

In Railway dashboard:

1. Go to project settings
2. Click **"Variables"**
3. Add these variables:

```
FLASK_ENV=production
SECRET_KEY=your-random-secret-key-here-generate-one
```

Generate a strong SECRET_KEY:
```bash
python -c "import secrets; print(secrets.token_hex(32))"
```

4. **IMPORTANT**: Add Database

   - Click **"Add-ons"**
   - Select **"PostgreSQL"**
   - Railway will automatically set `DATABASE_URL`

### **Step 6: Deploy!**

Click **"Deploy"** and Railway will:
- ✅ Install dependencies from `requirements.txt`
- ✅ Create PostgreSQL database
- ✅ Run `gunicorn app:app` (from Procfile)
- ✅ Generate public URL

---

## ✅ Your App is Live!

Railway will provide you:
```
🌐 URL: https://your-app-name.railway.app
📊 Dashboard: View logs, manage resources
🔄 Auto-deploys: Push to GitHub → Auto-deploy to Railway
```

---

## 📊 How Credentials Are Stored on Railway

### **Before (Local SQLite)**
```
Computer
  └── deepfake_users.db (local SQLite file)
      └── Passwords hashed + stored locally
```

### **After (Railway + PostgreSQL)**
```
Railway Cloud
  ├── PostgreSQL Database Server
  │   ├── user table (encrypted passwords)
  │   ├── prediction table (history)
  │   └── Automatic backups daily
  │
  └── File Storage
      └── uploads/ (images)
```

**Key Differences:**

| Aspect | Local | Railway |
|--------|-------|---------|
| **Storage** | SQLite file on your PC | PostgreSQL server in cloud |
| **Persistence** | Lost if you delete app | Persists automatically |
| **Backup** | Manual | Automatic daily |
| **Security** | Single point of failure | Distributed, secure |
| **Scalability** | Limited | Unlimited |
| **Access** | Local only | Global URL |

---

## 🔐 Credential Storage Details

### **User Credentials Flow (Railway)**

```
User Signs Up
    ↓
Password → SHA256 Hashed
    ↓
Stored in PostgreSQL Database (Railway)
    ↓
Encrypted at rest (Railway's security)
    ↓
Only retrievable if you know password
```

### **Database Location**

Railway automatically creates:
- **Database Host:** `dpg-[random].postgres.railway.internal`
- **Database Name:** `railway`
- **Credentials:** Stored as `DATABASE_URL` environment variable

You can view it in Railway dashboard under **"Variables"**

---

## 🛡️ Security Features on Railway

✅ **Automatic HTTPS/SSL**
- All traffic encrypted
- Railway provides free HTTPS certificate

✅ **Environment Variables**
- SECRET_KEY never exposed
- DATABASE_URL never in code

✅ **Database Security**
- Passwords hashed with bcrypt
- PostgreSQL default security

✅ **No Public Access to Database**
- Only your app can access DB
- IP whitelisting automatic

---

## 📈 What Gets Stored Where

### **PostgreSQL Database (Persistent)**
- User credentials (hashed passwords)
- Email addresses
- Prediction history
- Upload metadata
- Timestamps

### **File Storage**
- Uploaded images in `/uploads/` folder
- Railway uses persistent volumes

### **Backups**
- Railway: Daily automatic backups (7-day retention)
- You can: Export data anytime

---

## 🔄 Automatic Deployment

**Once deployed:**

```
You push code to GitHub
    ↓
GitHub webhook triggers
    ↓
Railway auto-deploys
    ↓
New version live in 2-3 minutes
```

**No manual re-deployment needed!**

---

## 💰 Pricing

Railway uses **pay-as-you-go** model:

- **First Month:** $5 credits free
- **PostgreSQL:** ~$5/month (for hobby projects)
- **App Hosting:** ~$5-10/month
- **Total:** ~$10-15/month for small usage

---

## 🐛 Troubleshooting

### **Deployment fails?**

1. Check logs in Railway dashboard
2. Verify `requirements.txt` has all packages
3. Ensure `Procfile` is correct
4. Add `FLASK_ENV=production` variable

### **Database not connecting?**

Railway auto-sets `DATABASE_URL`, but ensure:
- PostgreSQL add-on is enabled
- Environment variables are set
- `config.py` is updated

### **Images not uploading?**

Railway uses ephemeral storage by default:
- Create Railway "Volume" for `/uploads/`
- Persistent storage: $5/month for 1GB

---

## 📚 Files Created for Deployment

| File | Purpose |
|------|---------|
| `Procfile` | Tells Railway how to run app |
| `requirements.txt` | Python dependencies |
| `config.py` | Production configuration |
| `.gitignore` | Files to exclude from git |
| `RAILWAY_DEPLOYMENT.md` | This guide |

---

## 🎉 Final Checklist

- [ ] Git repository created
- [ ] Code pushed to GitHub
- [ ] Railway account created
- [ ] Connected GitHub to Railway
- [ ] PostgreSQL add-on added
- [ ] Environment variables set
- [ ] App deployed successfully
- [ ] Can access at public URL
- [ ] Sign up works
- [ ] Can upload images
- [ ] Predictions working
- [ ] History persists after reload

---

## ✅ Done!

Your deepfake detection app is now **live on Railway** with persistent database! 🚀

**Public URL:** `https://your-app-name.railway.app`

---

**For more info:** [Railway Documentation](https://docs.railway.app)
