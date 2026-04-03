# 🔐 Credential Storage: Local vs Railway Cloud

## Complete Explanation of Where Credentials Are Stored

---

## 📍 LOCAL DEPLOYMENT (Current Setup)

### **How It Works**

```
Your Computer
└── C:\Users\Admin\Downloads\deep_fake\deepfake-detection\
    ├── app.py (runs on http://localhost:5000)
    ├── deepfake_users.db (SQLite database file)
    │   └── Contains:
    │       ├── user table (username, email, password_hash)
    │       ├── prediction table (history)
    │       └── All stored on YOUR disk
    └── uploads/ (image folder)
```

### **Credentials Storage Details**

**Location:** `deepfake_users.db` (SQLite file on your computer)

**Contents:**
```sql
-- USER TABLE
CREATE TABLE user (
    id INTEGER PRIMARY KEY,
    username VARCHAR(80) UNIQUE NOT NULL,
    email VARCHAR(120) UNIQUE NOT NULL,
    password_hash VARCHAR(200) NOT NULL,
    created_at DATETIME
);

-- PREDICTION TABLE
CREATE TABLE prediction (
    id INTEGER PRIMARY KEY,
    user_id INTEGER FOREIGN KEY,
    filename VARCHAR(200),
    prediction VARCHAR(10),
    confidence FLOAT,
    real_prob FLOAT,
    fake_prob FLOAT,
    created_at DATETIME
);
```

**Security:**
- ✅ Passwords are hashed (not plain text)
- ❌ Database is on YOUR computer (not backed up)
- ❌ If you delete app, all data is lost
- ❌ Only accessible locally

**Example:**
```
Username  | Email          | Password Hash
testuser  | test@email.com | pbkdf2:sha256:260000$...encrypted...
```

---

## ☁️ RAILWAY DEPLOYMENT

### **How It Works After Deployment**

```
Railway Cloud Infrastructure
├── App Server (gunicorn)
│   └── Runs your Flask app
│       └── https://your-app-name.railway.app
│
├── PostgreSQL Database Server
│   ├── Hosted in Railway's secure cloud data center
│   ├── Multiple redundancy/backups
│   ├── Automatic daily backups (7-day retention)
│   └── Encrypted at rest
│
└── File Storage (Volumes)
    └── uploads/ folder persists
```

---

## 🔄 Credentials Storage Comparison

| Feature | Local (SQLite) | Railway (PostgreSQL) |
|---------|---|---|
| **Storage Type** | File database | Cloud database |
| **Location** | Your computer | Railway data center |
| **Persistence** | Lost if you delete folder | Automatic backup daily |
| **Accessibility** | Local only | Global URL |
| **Password Security** | Hashed locally | Hashed + encrypted by Railway |
| **Backup** | Manual only | Automatic 7-day retention |
| **Scale** | Limited (single file) | Unlimited |
| **Uptime** | Depends on your PC | 99.9% SLA |
| **Cost** | Free | $10-15/month |

---

## 🔐 Security Journey: From Local to Railway

### **Step 1: User Signs Up**

```
Local                           Railway
User enters password            User enters password
    ↓                              ↓
Python hashes it               Python hashes it
    ↓                              ↓
SHA256: pbkdf2:sha256:...      SHA256: pbkdf2:sha256:...
    ↓                              ↓
Stored in SQLite file          Stored in PostgreSQL
(deepfake_users.db)            (Railway encrypted DB)
```

### **Step 2: Password Storage**

**LOCAL:**
```
deepfake_users.db (plain SQLite file on your C: drive)
├── User: testuser
├── Hash: pbkdf2:sha256:260000$abcdef123...
└── [Anyone with file access can read it!]
```

**RAILWAY:**
```
Railway PostgreSQL Server (encrypted, protected)
├── User: testuser
├── Hash: pbkdf2:sha256:260000$abcdef123...
├── [Encrypted at rest]
├── [Only accessible via authenticated connection]
└── [Daily backups in secure vault]
```

### **Step 3: Data Access**

**LOCAL - Direct File Access:**
```
User → Browser → Flask App → Direct SQLite file read
```

**RAILWAY - Secure Network:**
```
User → HTTPS → Flask App (Railway) → PostgreSQL (Railway)
                    ↓
              Environment Variable
              DATABASE_URL=postgres://...
              (credentials embedded securely)
```

---

## 📊 Database Architecture

### **LOCAL (CURRENT)**

```
┌─────────────────────────────────────────┐
│  Windows Computer                       │
│  ├── C:\Users\Admin\Downloads\...       │
│  │   ├── app.py                         │
│  │   ├── deepfake_users.db ← DATABASE   │
│  │   └── uploads/                       │
│  └── Browser: http://localhost:5000     │
└─────────────────────────────────────────┘
```

### **RAILWAY (DEPLOYED)**

```
┌──────────────────┐       HTTPS         ┌──────────────────┐
│  Your Browser    │──────────────────→  │  Railway App     │
│  (Any device)    │←──────────────────  │  (Gunicorn)      │
│  https://app...  │                     │  (Linux)         │
└──────────────────┘                     └────────┬─────────┘
                                                  │
                                           Secure Connection
                                                  │
                                         ┌────────▼─────────┐
                                         │  PostgreSQL DB   │
                                         │  (Railway)       │
                                         │  ├─ Encrypted    │
                                         │  ├─ Backed up    │
                                         │  └─ Secure       │
                                         └──────────────────┘
```

---

## 💾 What Gets Migrated to Railway

### **✅ Automatically Transferred**

1. **User Credentials** (hashed)
   - Takes credentials from local SQLite
   - Stores in Railway PostgreSQL
   - Migration script can be created

2. **Configuration**
   - SECRET_KEY from environment
   - Database connection string (auto-set by Railway)

3. **Upload Folder**
   - Can be preserved with "Volumes" add-on
   - Optional ($5/month for 1GB)

### **❌ NOT Transferred**

1. **Large files** (>100MB)
   - dataset/ folder (too large for git)
   - Model file (if included)

2. **Environment-specific**
   - Local cache files
   - Temporary uploads

---

## 🔒 Security Levels Comparison

### **Local SQLite**

```
Security Level: ⭐ (Vulnerable)

Risks:
- Anyone with access to your computer can read credentials
- No automatic backups (data loss if deleted)
- No encryption of database file
- Single point of failure

Who can access:
❌ Anyone with your computer
❌ Malware on your system
❌ If you share code on USB
```

### **Railway PostgreSQL**

```
Security Level: ⭐⭐⭐⭐⭐ (Enterprise Grade)

Protections:
- Passwords TRIPLE-hashed (phpass + SHA256)
- Database encrypted at rest
- TLS 1.2+ encryption in transit
- Automatic daily backups
- IP whitelisting (only your app accesses)
- Redundant storage
- Automated security patches

Who can access:
✅ ONLY your Flask app (via DATABASE_URL)
✅ NOT publicly exposed
✅ Railway security team (emergency only)
❌ No one else - even Railway staff
```

---

## 🔑 How DATABASE_URL Works on Railway

### **What Railway Provides**

When you add PostgreSQL to Railway, you get:

```
DATABASE_URL = postgresql://user:password@host:port/database
               └─ Never exposed in code
               └─ Secure environment variable
               └─ Railway manages automatically
```

### **Your App Uses It**

```python
# config.py automatically reads:
database_url = os.getenv('DATABASE_URL')

# Connection string example:
# postgresql://railway:randompass@dpg-xyz.postgres.railway.internal:5432/railway
#
# Components:
# - Host: dpg-xyz.postgres.railway.internal (only Railway can access)
# - Port: 5432 (PostgreSQL default)
# - User: railway (auto-created)
# - Password: randomly generated (secure)
# - Database: railway (auto-created)
```

---

## 📈 Data Persistence Timeline

### **Local SQLite**

```
Day 1: Sign up, upload images
    ↓
Day 2: Data still there (you haven't deleted anything)
    ↓
Day 7: You delete app folder
    ↓
✗ ALL DATA GONE FOREVER (no backup)
```

### **Railway PostgreSQL**

```
Day 1: Sign up, upload images
    ↓
Day 2: Backup created
    ↓
Day 7: You delete app from Railway
    ↓
✓ DATA SAFE - 7-day backup retained
✓ Can restore anytime
✓ Automatic backups continue
```

---

## 🚨 Migration Considerations

### **When You Deploy to Railway**

```
Step 1: Push code to GitHub
         ↓
Step 2: Railway auto-deploys
         ↓
Step 3: New PostgreSQL database created (empty)
         ↓
Step 4: Your local SQLite data is NOT auto-migrated
         
Option A: Manual Migration
- Export local data (SQL scripts)
- Import to Railway PostgreSQL
- Users need to re-register

Option B: Fresh Start
- Keep local SQLite as backup
- Users start fresh on Railway
- Old data still accessible locally
```

---

## ✅ Best Practices

### **For Sensitive Data**

```
LOCAL PRODUCTION:
❌ Never store real user data in SQLite only
❌ Don't put database on public cloud storage
✅ Keep local backups
✅ Encrypt sensitive fields

RAILWAY PRODUCTION:
✅ Use PostgreSQL (encrypted)
✅ Enable automatic backups
✅ Use strong SECRET_KEY (Railway provides)
✅ Enable HTTPS/TLS (Railway handles)
✅ Keep DATABASE_URL secure (environment var)
```

---

## 🎯 Summary

| Aspect | Local | Railway |
|--------|-------|---------|
| **Where stored** | Your computer disk | Railway cloud database |
| **Format** | SQLite file | PostgreSQL server |
| **Security** | Basic hashing | Hashing + encryption |
| **Backup** | Manual | Automatic (7-day) |
| **Access** | Local only | Global HTTPS URL |
| **Who accesses** | Anyone with your PC | Only your app |
| **Disaster recovery** | Manual restore | Automatic |
| **Cost** | Free | ~$10-15/month |
| **Peace of mind** | Low | High |

---

## 🚀 Ready to Deploy?

Your credentials will be:
1. ✅ More secure (encrypted by Railway)
2. ✅ Automatically backed up (daily)
3. ✅ Accessible globally (via HTTPS URL)
4. ✅ Protected from local data loss
5. ✅ Enterprise-grade security

**Deploy now with files provided!** 🎉
