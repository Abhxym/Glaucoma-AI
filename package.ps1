$deploy_dir = "c:\Users\Admin\OneDrive\Desktop\glaucoma_deployment"
New-Item -ItemType Directory -Force -Path $deploy_dir
New-Item -ItemType Directory -Force -Path "$deploy_dir\inference"
New-Item -ItemType Directory -Force -Path "$deploy_dir\models"
New-Item -ItemType Directory -Force -Path "$deploy_dir\checkpoints"
New-Item -ItemType Directory -Force -Path "$deploy_dir\configs"
New-Item -ItemType Directory -Force -Path "$deploy_dir\data"

Copy-Item "inference\predict.py" -Destination "$deploy_dir\inference"
Copy-Item "inference\biomarkers.py" -Destination "$deploy_dir\inference"
Copy-Item "inference\__init__.py" -Destination "$deploy_dir\inference" -ErrorAction SilentlyContinue

Copy-Item "models\yolo_detector.py" -Destination "$deploy_dir\models"
Copy-Item "models\deep_classifier.py" -Destination "$deploy_dir\models"
Copy-Item "models\unetpp.py" -Destination "$deploy_dir\models"
Copy-Item "models\__init__.py" -Destination "$deploy_dir\models" -ErrorAction SilentlyContinue

Copy-Item "checkpoints\yolo_disc.pt" -Destination "$deploy_dir\checkpoints"
Copy-Item "checkpoints\unetpp.pt" -Destination "$deploy_dir\checkpoints"
Copy-Item "checkpoints\deep_classifier.pt" -Destination "$deploy_dir\checkpoints"
Copy-Item "checkpoints\meta_classifier.json" -Destination "$deploy_dir\checkpoints"
Copy-Item "checkpoints\meta_classifier_metadata.json" -Destination "$deploy_dir\checkpoints"

Copy-Item "configs\config.yaml" -Destination "$deploy_dir\configs"
Copy-Item "data\dataset.py" -Destination "$deploy_dir\data"
Copy-Item "data\__init__.py" -Destination "$deploy_dir\data" -ErrorAction SilentlyContinue

Compress-Archive -Path "$deploy_dir\*" -DestinationPath "c:\Users\Admin\OneDrive\Desktop\glaucoma_model_deployment.zip" -Force
