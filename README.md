docker run -v ./results:/app/results -v ./data:/app/data --rm lab4_1 train

docker run -v ./val_results:/app/val_results -v ./data:/app/val_data -v ./results/train/weights/best.pt:/app/best.pt  lab4_1 val --weights best.pt