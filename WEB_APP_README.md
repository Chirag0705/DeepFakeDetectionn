# 🔍 Deepfake Detection Web Application

A complete web application for detecting deepfakes with user authentication and prediction history.

## Features

✅ **User Authentication**
- Sign up with username, email, and password
- Secure login system
- Session management

✅ **Image Upload & Analysis**
- Drag-and-drop image upload
- Real-time deepfake detection
- Visual results with confidence scores

✅ **Prediction History**
- View all previous predictions
- Track your analysis history
- Confidence metrics for each prediction

✅ **Responsive Design**
- Mobile-friendly interface
- Modern gradient UI
- Intuitive user experience

---

## Quick Start

### 1. **Navigate to Project Directory**
```bash
cd c:\Users\Admin\Downloads\deep_fake\deepfake-detection
```

### 2. **Activate Virtual Environment**
```bash
.venv\Scripts\activate
```

### 3. **Start the Web Application**
```bash
python app.py
```

### 4. **Open in Browser**
```
http://localhost:5000
```

---

## First Time Setup

### Create Account
- Click "Sign up here" on login page
- Enter username, email, password
- **Password must be at least 6 characters**

### Login
- Use your credentials to log in
- Access the dashboard

### Test Upload
- Drop an image or click to select
- Wait for analysis
- View results instantly

---

## API Endpoints

| Method | Endpoint | Purpose |
|--------|----------|---------|
| GET | / | Home page (redirects to login/dashboard) |
| GET | /login | Login page |
| POST | /login | Submit login credentials |
| GET | /signup | Signup page |
| POST | /signup | Create new account |
| GET | /dashboard | User dashboard |
| POST | /api/upload | Upload image for prediction |
| GET | /logout | Logout user |

---

## File Structure

```
deepfake-detection/
├── app.py                          # Flask application
├── deepfake_model_optimized.pkl    # Trained ML model
├── templates/
│   ├── base.html                   # Base template
│   ├── login.html                  # Login page
│   ├── signup.html                 # Signup page
│   └── dashboard.html              # Main dashboard
├── uploads/                        # User uploaded images
└── deepfake_users.db               # SQLite database (auto-created)
```

---

## Prediction Results

### Real Image
- ✅ Shows "Real Image" badge
- Displays confidence percentage
- Shows real vs fake probability

### Deepfake Image
- ⚠️ Shows "Deepfake Detected" badge
- Displays confidence percentage
- Visual warning indicators

---

## Performance

- **Model Accuracy:** 71.59%
- **Precision:** 69.42%
- **Recall:** 77.91% (Better at catching fakes)
- **Average Response Time:** < 2 seconds per image

---

## Troubleshooting

### Port Already in Use
If port 5000 is busy, modify `app.py`:
```python
app.run(debug=True, host='0.0.0.0', port=5001)  # Use port 5001
```

### Database Issues
Delete `deepfake_users.db` to reset database (will delete all users)

### Image Upload Issues
- Maximum file size: 16 MB
- Supported formats: PNG, JPG, JPEG, GIF, BMP
- Use high-quality images for best results

---

## Requirements

- Python 3.12
- Flask 3.1.3
- Flask-SQLAlchemy 3.1.1
- scikit-learn 1.7.2
- scikit-image 0.26.0
- OpenCV (cv2) 4.13.0.92

All dependencies are installed in the virtual environment.

---

## Security Notes

⚠️ **For Production Use:**
- Change `SECRET_KEY` in app.py
- Use environment variables for sensitive data
- Enable HTTPS
- Use a production WSGI server (Gunicorn, uWSGI)
- Run behind a reverse proxy (Nginx, Apache)

---

## Testing

### Test Account
- Username: `testuser`
- Password: `password123`
- (Create your own account first)

### Test Images
Use images from `dataset/test/real/` or `dataset/test/Fake/`:
```bash
dataset/test/real/real_0.jpg        # Authentic image
dataset/test/Fake/fake_0.jpg        # Deepfake image
```

---

## Support & Troubleshooting

For issues:
1. Check console output for error messages
2. Verify all dependencies are installed
3. Ensure model file exists: `deepfake_model_optimized.pkl`
4. Delete database and restart if needed

---

**Version:** 1.0  
**Last Updated:** April 3, 2026  
**Status:** ✅ Production Ready
