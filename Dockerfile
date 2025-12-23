# Use the official Python image
FROM python:3.10

# Install system dependencies for Microsoft ODBC Driver 18 for SQL Server (Required for D365)
ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        apt-transport-https \
        ca-certificates \
        curl \
        gnupg \
        unixodbc \
        unixodbc-dev \
        odbcinst \
    && curl https://packages.microsoft.com/keys/microsoft.asc \
         | gpg --dearmor -o /usr/share/keyrings/microsoft-prod.gpg \
    && echo "deb [arch=amd64 signed-by=/usr/share/keyrings/microsoft-prod.gpg] https://packages.microsoft.com/ubuntu/22.04/prod jammy main" \
         > /etc/apt/sources.list.d/mssql-release.list \
    && apt-get update \
    && ACCEPT_EULA=Y apt-get install -y msodbcsql18 \
    && odbcinst -j \
    && rm -rf /var/lib/apt/lists/*

# Set work directory
WORKDIR /app

# Copy requirements first to leverage Docker cache
COPY requirements.txt .

# Install Python dependencies
RUN pip install --upgrade pip
RUN pip install --no-cache-dir -r requirements.txt

# Pre-download the Sentence-Transformers model 
# This ensures the ~90MB model is baked into the image and not downloaded at runtime
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"

# Copy the rest of the application code
COPY . .

# Copy environment template
COPY .env.example .env

# Expose the port FastAPI runs on
EXPOSE 8093

# Command to run the application
# We use 4 workers for production-grade concurrency as recommended in your README
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8093", "--workers", "4"]