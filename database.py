import pyodbc
import re
import os
from werkzeug.security import generate_password_hash, check_password_hash

# Database configuration - uses environment variables with fallback defaults
DB_CONFIG = {
    'server': os.getenv('DB_SERVER', 'DESKTOP-2R6Q9CL'),
    'database': os.getenv('DB_NAME', 'Plant-Disease-Detection-DB'),
    'username': os.getenv('DB_USERNAME', 'sa'),
    'password': os.getenv('DB_PASSWORD', '123'),
    'driver': '{ODBC Driver 17 for SQL Server}',
    'trusted_connection': False,
    'encrypt': True,
    'trust_server_certificate': True
}

def get_connection_string():
    """Generate connection string for SQL Server"""
    # Try to detect available ODBC driver
    available_drivers = [driver for driver in pyodbc.drivers() if 'SQL Server' in driver]
    
    if not available_drivers:
        # Fallback to default driver name
        driver = DB_CONFIG['driver']
    else:
        # Use the latest available driver (usually the last one in the list)
        driver = available_drivers[-1]
        print(f"📌 Using ODBC Driver: {driver}")
    
    conn_str = (
        f"DRIVER={{{driver}}};"
        f"SERVER={DB_CONFIG['server']};"
        f"DATABASE={DB_CONFIG['database']};"
        f"UID={DB_CONFIG['username']};"
        f"PWD={DB_CONFIG['password']};"
        f"Encrypt={'yes' if DB_CONFIG['encrypt'] else 'no'};"
        f"TrustServerCertificate={'yes' if DB_CONFIG['trust_server_certificate'] else 'no'};"
    )
    return conn_str

def get_db_connection():
    """Create and return a database connection"""
    try:
        conn = pyodbc.connect(get_connection_string())
        return conn
    except pyodbc.Error as e:
        print(f"❌ Database connection error: {e}")
        return None

def init_database():
    """Initialize database and create users table if it doesn't exist"""
    conn = get_db_connection()
    if conn is None:
        return False
    
    try:
        cursor = conn.cursor()
        
        # Create users table if it doesn't exist
        create_users_table = """
        IF NOT EXISTS (SELECT * FROM sys.objects WHERE object_id = OBJECT_ID(N'[dbo].[users]') AND type in (N'U'))
        BEGIN
            CREATE TABLE [dbo].[users] (
                [id] INT IDENTITY(1,1) PRIMARY KEY,
                [name] NVARCHAR(100) NOT NULL,
                [username] NVARCHAR(50) NOT NULL UNIQUE,
                [email] NVARCHAR(100) NOT NULL UNIQUE,
                [password] NVARCHAR(255) NOT NULL,
                [created_at] DATETIME DEFAULT GETDATE()
            )
        END
        """
        cursor.execute(create_users_table)
        
        # Create predictions table if it doesn't exist
        create_predictions_table = """
        IF NOT EXISTS (SELECT * FROM sys.objects WHERE object_id = OBJECT_ID(N'[dbo].[predictions]') AND type in (N'U'))
        BEGIN
            CREATE TABLE [dbo].[predictions] (
                [id] INT IDENTITY(1,1) PRIMARY KEY,
                [user_id] INT NOT NULL,
                [filename] NVARCHAR(255) NOT NULL,
                [predicted_class] NVARCHAR(200) NOT NULL,
                [confidence] FLOAT NOT NULL,
                [disease_name] NVARCHAR(200),
                [disease_cause] NVARCHAR(MAX),
                [disease_cure] NVARCHAR(MAX),
                [image_path] NVARCHAR(500),
                [created_at] DATETIME DEFAULT GETDATE(),
                FOREIGN KEY ([user_id]) REFERENCES [dbo].[users]([id]) ON DELETE CASCADE
            )
        END
        """
        cursor.execute(create_predictions_table)
        conn.commit()
        print("✅ Database initialized successfully!")
        return True
    except pyodbc.Error as e:
        print(f"❌ Error initializing database: {e}")
        return False
    except Exception as e:
        print(f"❌ Unexpected error initializing database: {e}")
        import traceback
        traceback.print_exc()
        return False
    finally:
        if conn:
            conn.close()

def validate_name(name):
    """Validate that name doesn't contain numbers"""
    if not name or not name.strip():
        return False, "Name is required"
    if re.search(r'\d', name):
        return False, "Name cannot contain numbers"
    return True, ""

def validate_email(email):
    """Validate that email is @gmail.com"""
    if not email or not email.strip():
        return False, "Email is required"
    if not email.endswith('@gmail.com'):
        return False, "Email must be a @gmail.com address"
    # Basic email format validation
    email_pattern = r'^[a-zA-Z0-9._%+-]+@gmail\.com$'
    if not re.match(email_pattern, email):
        return False, "Invalid email format"
    return True, ""

def validate_registration_data(data):
    """Validate all registration fields"""
    errors = []
    
    # Validate name
    name_valid, name_error = validate_name(data.get('name', ''))
    if not name_valid:
        errors.append(name_error)
    
    # Validate username
    username = data.get('username', '').strip()
    if not username:
        errors.append("Username is required")
    
    # Validate email
    email_valid, email_error = validate_email(data.get('email', ''))
    if not email_valid:
        errors.append(email_error)
    
    # Validate password (minimum length requirement)
    password = data.get('password', '').strip()
    if not password:
        errors.append("Password is required")
    elif len(password) < 6:
        errors.append("Password must be at least 6 characters long")
    
    # Validate confirm password
    confirm_password = data.get('confirmPassword', '').strip()
    if not confirm_password:
        errors.append("Confirm Password is required")
    elif password != confirm_password:
        errors.append("Passwords do not match")
    
    return len(errors) == 0, errors

def register_user(name, username, email, password):
    """Register a new user in the database"""
    conn = get_db_connection()
    if conn is None:
        return False, "Database connection failed"
    
    try:
        cursor = conn.cursor()
        
        # Check if username already exists
        cursor.execute("SELECT id FROM users WHERE username = ?", (username,))
        if cursor.fetchone():
            return False, "Username already exists"
        
        # Check if email already exists
        cursor.execute("SELECT id FROM users WHERE email = ?", (email,))
        if cursor.fetchone():
            return False, "Email already exists"
        
        # Hash password before storing
        hashed_password = generate_password_hash(password)
        
        # Insert new user
        cursor.execute(
            "INSERT INTO users (name, username, email, password) VALUES (?, ?, ?, ?)",
            (name, username, email, hashed_password)
        )
        conn.commit()
        return True, "Registration successful"
    except pyodbc.Error as e:
        print(f"❌ Error registering user: {e}")
        return False, f"Registration failed: {str(e)}"
    except Exception as e:
        print(f"❌ Unexpected error registering user: {e}")
        import traceback
        traceback.print_exc()
        return False, f"Registration failed: {str(e)}"
    finally:
        if conn:
            conn.close()

def authenticate_user(email_or_username, password):
    """Authenticate user by email or username"""
    conn = get_db_connection()
    if conn is None:
        print("❌ Database connection failed in authenticate_user")
        return False, "Database connection failed"
    
    try:
        cursor = conn.cursor()
        
        # Try to find user by email or username (get password hash)
        cursor.execute(
            "SELECT id, name, username, email, password FROM users WHERE email = ? OR username = ?",
            (email_or_username, email_or_username)
        )
        user = cursor.fetchone()
        
        if not user:
            print(f"❌ User not found: {email_or_username}")
            return False, "Invalid email/username or password"
        
        # Check password - handle both hashed and plain text passwords (for migration)
        stored_password = user[4]
        if not stored_password:
            print(f"❌ No password found for user: {email_or_username}")
            return False, "Invalid email/username or password"
        
        # Check if password is hashed (starts with hash algorithm prefix like "scrypt:", "pbkdf2:", etc.)
        is_hashed = stored_password.startswith(('scrypt:', 'pbkdf2:', 'pbkdf2:sha256:', 'argon2:'))
        
        if is_hashed:
            # Password is hashed, use check_password_hash
            password_match = check_password_hash(stored_password, password)
            print(f"🔍 Password check (hashed) for {email_or_username}: {'✅ Match' if password_match else '❌ No match'}")
        else:
            # Password is plain text (legacy users), compare directly
            password_match = (stored_password == password)
            print(f"🔍 Password check (plain text) for {email_or_username}: {'✅ Match' if password_match else '❌ No match'}")
            if password_match:
                # Auto-upgrade: hash the password and update in database
                print(f"⚠️ Upgrading plain text password to hash for user: {email_or_username}")
                try:
                    hashed_password = generate_password_hash(password)
                    cursor.execute(
                        "UPDATE users SET password = ? WHERE id = ?",
                        (hashed_password, user[0])
                    )
                    conn.commit()
                    print(f"✅ Password upgraded to hash for user: {email_or_username}")
                except Exception as e:
                    print(f"⚠️ Warning: Could not upgrade password to hash: {e}")
                    # Continue with login even if upgrade fails
        
        if password_match:
            return True, {
                'id': user[0],
                'name': user[1],
                'username': user[2],
                'email': user[3]
            }
        else:
            print(f"❌ Password mismatch for user: {email_or_username}")
            return False, "Invalid email/username or password"
    except pyodbc.Error as e:
        print(f"❌ Database error authenticating user: {e}")
        return False, f"Authentication failed: {str(e)}"
    except Exception as e:
        print(f"❌ Unexpected error authenticating user: {e}")
        import traceback
        traceback.print_exc()
        return False, f"Authentication failed: {str(e)}"
    finally:
        if conn:
            conn.close()

def save_prediction(user_id, filename, predicted_class, confidence, disease_name=None, disease_cause=None, disease_cure=None, image_path=None):
    """Save a prediction to the database"""
    conn = get_db_connection()
    if conn is None:
        return False, "Database connection failed"
    
    try:
        cursor = conn.cursor()
        cursor.execute(
            """INSERT INTO predictions (user_id, filename, predicted_class, confidence, disease_name, disease_cause, disease_cure, image_path)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (user_id, filename, predicted_class, confidence, disease_name, disease_cause, disease_cure, image_path)
        )
        conn.commit()
        return True, "Prediction saved successfully"
    except pyodbc.Error as e:
        print(f"❌ Error saving prediction: {e}")
        return False, f"Failed to save prediction: {str(e)}"
    except Exception as e:
        print(f"❌ Unexpected error saving prediction: {e}")
        import traceback
        traceback.print_exc()
        return False, f"Failed to save prediction: {str(e)}"
    finally:
        if conn:
            conn.close()

def get_user_predictions(user_id, limit=50):
    """Get all predictions for a user"""
    conn = get_db_connection()
    if conn is None:
        return []
    
    try:
        cursor = conn.cursor()
        cursor.execute(
            """SELECT id, filename, predicted_class, confidence, disease_name, disease_cause, disease_cure, 
                      image_path, created_at
               FROM predictions 
               WHERE user_id = ? 
               ORDER BY created_at DESC""",
            (user_id,)
        )
        
        predictions = []
        for row in cursor.fetchall():
            predictions.append({
                'id': row[0],
                'filename': row[1],
                'predicted_class': row[2],
                'confidence': row[3],
                'disease_name': row[4],
                'disease_cause': row[5],
                'disease_cure': row[6],
                'image_path': row[7],
                'created_at': row[8]
            })
        return predictions
    except pyodbc.Error as e:
        print(f"❌ Error retrieving predictions: {e}")
        return []
    except Exception as e:
        print(f"❌ Unexpected error retrieving predictions: {e}")
        import traceback
        traceback.print_exc()
        return []
    finally:
        if conn:
            conn.close()

