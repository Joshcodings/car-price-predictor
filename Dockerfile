# Use a lightweight python library explicitly supporting Python 3.11 architecture
FROM python:3.11-slim

# Creates the Application work directory in the linux image
WORKDIR /app

# Upgrade pip securely
RUN pip install --upgrade pip

# Moves the requirements into Docker and installs all required ML/Web libraries
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Migrate your local files into the Docker container image
COPY . .

# Sets permissions to run seamlessly without 'Root' on Hugging Face Spaces (required by HF)
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH

# Change working space permissions
WORKDIR $HOME/app
COPY --chown=user . $HOME/app

# Hugging Face enforces Web Apps to natively run on 7860
EXPOSE 7860

# We use Gunicorn to run the Flask app because it handles multithreading properly for ML models
CMD ["gunicorn", "-b", "0.0.0.0:7860", "app:app"]
