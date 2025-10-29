# Dockerfile
FROM python:3.9-slim

# Set working directory
WORKDIR /app

# Copy dependency file and install dependencies
COPY requirements.txt requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

# Copy all files to the working directory
COPY . .

# Expose port 8000 (adjust if needed by your cloud platform)
EXPOSE 8000

# Run the FastAPI server using uvicorn
CMD ["sh", "-c", "uvicorn server:app --host 0.0.0.0 --port ${PORT:-8000}"]
