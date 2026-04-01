document.addEventListener('DOMContentLoaded', () => {
    const form = document.getElementById('predictionForm');
    const submitBtn = document.getElementById('submitBtn');
    const btnText = document.querySelector('.btn-text');
    const btnLoader = document.getElementById('btnLoader');
    const resultContainer = document.getElementById('resultContainer');
    const predictedPriceEl = document.getElementById('predictedPrice');
    const predictionSubtextEl = document.getElementById('predictionSubtext');
    const errorContainer = document.getElementById('errorContainer');
    const errorTextEl = document.getElementById('errorText');

    form.addEventListener('submit', async (e) => {
        e.preventDefault();

        // 1. UI Loading State
        btnText.textContent = "Calculating...";
        btnLoader.classList.remove('hidden');
        submitBtn.disabled = true;
        resultContainer.classList.add('hidden');
        errorContainer.classList.add('hidden');

        // 2. Gather form data
        const formData = new FormData(form);
        const data = Object.fromEntries(formData.entries());
        
        // 3. Setup fetch request
        try {
            const response = await fetch('/predict', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                },
                body: JSON.stringify(data)
            });

            const result = await response.json();

            if (result.success) {
                // Success: Display prediction
                predictedPriceEl.textContent = result.formatted_price;
                predictionSubtextEl.textContent = `Based on a ${data.prod_year} ${data.manufacturer} with ${parseInt(data.mileage).toLocaleString()} km`;
                resultContainer.classList.remove('hidden');
                
                // Ensure nice animation trigger
                resultContainer.style.animation = 'none';
                resultContainer.offsetHeight; /* trigger reflow */
                resultContainer.style.animation = null; 
                
            } else {
                // Backend handled Error
                errorTextEl.textContent = result.error || "An error occurred during prediction.";
                errorContainer.classList.remove('hidden');
            }
        } catch (error) {
            // Network or Fetch Error
            errorTextEl.textContent = "Failed to connect to the prediction server. Please try again.";
            errorContainer.classList.remove('hidden');
            console.error(error);
        } finally {
            // Restore UI state
            btnText.textContent = "Predict Market Price";
            btnLoader.classList.add('hidden');
            submitBtn.disabled = false;
        }
    });
});
