FROM ultralytics/ultralytics:latest
WORKDIR /app
COPY scripts/run.py /app/run.py
ENTRYPOINT ["python", "run.py"]
CMD ["train"]