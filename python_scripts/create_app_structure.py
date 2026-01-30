import os

# Base structure pattern for every app
APP_STRUCTURE = {
    "__init__.py": "",
    "models.py": "",
    "crud.py": "",
    "routes.py": "",
    "services.py": "",
    "schemas": {
        "__init__.py": "",
        "request.py": "",
        "response.py": ""
    },
    "tests": {
        "__init__.py": "",
        "test_placeholder.py": "# Add your tests here\n"
    }
}

BASE_DIR = os.path.join(os.getcwd(), "apps")

def create_structure(base_path, structure):
    for name, content in structure.items():
        path = os.path.join(base_path, name)
        if isinstance(content, dict):
            # Create folder if missing
            if not os.path.exists(path):
                os.makedirs(path)
                print(f"📁 Created folder: {path}")
            create_structure(path, content)
        else:
            # Create file if missing
            if not os.path.exists(path):
                with open(path, "w", encoding="utf-8") as f:
                    f.write(content)
                print(f"📄 Created file: {path}")

def main():
    app_name = input("Enter app name (e.g., health_profile): ").strip()
    if not app_name:
        print("❌ App name cannot be empty.")
        return

    app_path = os.path.join(BASE_DIR, app_name)
    
    if not os.path.exists(app_path):
        os.makedirs(app_path)
        print(f"📁 Created new app directory: {app_path}")
    else:
        print(f"✅ App directory already exists: {app_path}")
    
    create_structure(app_path, APP_STRUCTURE)
    print(f"\n🎯 App structure for '{app_name}' verified and created successfully.")

if __name__ == "__main__":
    main()
