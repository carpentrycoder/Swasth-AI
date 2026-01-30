import os

def create_project_structure():
    # Base directory
    base_dir = "swasthyaai"
    
    # Directory structure
    directories = [
        "apps",
        "apps/health_profile/api", "apps/health_profile/db", "apps/health_profile/schemas", "apps/health_profile/services",
        "apps/diet/api", "apps/diet/db", "apps/diet/schemas", "apps/diet/services",
        "apps/interactions/api", "apps/interactions/db", "apps/interactions/schemas", "apps/interactions/services",
        "apps/risk/api", "apps/risk/models", "apps/risk/schemas", "apps/risk/services",
        "apps/exercise/api", "apps/exercise/schemas", "apps/exercise/services",
        "apps/symptoms/api", "apps/symptoms/models", "apps/symptoms/schemas", "apps/symptoms/services",
        "apps/goals/api", "apps/goals/models", "apps/goals/schemas", "apps/goals/services",
        "apps/core", "apps/common/utils", "apps/common/services",
        "db", "db/migrations"
    ]
    
    # Create base directory
    os.makedirs(base_dir, exist_ok=True)
    os.chdir(base_dir)
    
    # Create all directories
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        print(f"Created: {directory}")
    
    # Create __init__.py files
    init_files = [
        "apps/__init__.py",
        "apps/health_profile/__init__.py",
        "apps/diet/__init__.py", 
        "apps/interactions/__init__.py",
        "apps/risk/__init__.py",
        "apps/exercise/__init__.py",
        "apps/symptoms/__init__.py",
        "apps/goals/__init__.py",
        "apps/core/__init__.py",
        "apps/common/__init__.py"
    ]
    
    for init_file in init_files:
        open(init_file, 'w').close()
        print(f"Created: {init_file}")
    
    # Create main files
    files = {
        "main.py": "# FastAPI main application\n",
        "startup.py": "# Application startup configuration\n", 
        "celery_app.py": "# Celery configuration\n",
        "requirements.txt": """fastapi==0.104.1
uvicorn[standard]==0.24.0
sqlalchemy==2.0.23
psycopg2-binary==2.9.8
redis==5.0.1
python-dotenv==1.0.0
pytesseract==0.3.10
opencv-python==4.8.1.78
torch==2.1.1
scikit-learn==1.3.2
pandas==2.1.3
numpy==1.25.2""",
        ".env": "# Environment variables\n",
        "README.md": "# SwasthyaAI - AI-powered Health Companion\n",
        "docker-compose.yml": "# Docker compose configuration\n",
        "Dockerfile": "# Docker configuration\n"
    }
    
    for filename, content in files.items():
        with open(filename, 'w') as f:
            f.write(content)
        print(f"Created: {filename}")
    
    print(f"\n✅ Project structure created successfully in '{os.getcwd()}'!")

if __name__ == "__main__":
    create_project_structure()
