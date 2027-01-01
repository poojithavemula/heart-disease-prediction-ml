document.getElementById('predictForm').addEventListener('submit', async function(e) {
    e.preventDefault();
      
    // Get form data
    const formData = new FormData(e.target);
    const data = {};
      
    // Manually extract and convert to numbers
    for (let [key, value] of formData.entries()) {
      data[key] = Number(value);
    }
      
    console.log('Sending data:', data); // Debug log
      
    // Show loader, hide previous results
    document.getElementById('loader').style.display = 'block';
    document.getElementById('result').style.display = 'none';
    document.getElementById('error').style.display = 'none';
      
    try {
      // Send POST request to Flask backend
      const response = await fetch("http://127.0.0.1:5000/predict", {
        method: "POST",
        headers: {
          "Content-Type": "application/json"
        },
        body: JSON.stringify(data)
      });
        
      const result = await response.json();
        
      // Hide loader
      document.getElementById('loader').style.display = 'none';
        
      if (result.error) {
        // Show error
        document.getElementById('error').textContent = 'Error: ' + result.error;
        document.getElementById('error').style.display = 'block';
      } else {
        // Show result
        const resultDiv = document.getElementById('result');
        const isDisease = result.prediction === 1;
          
        resultDiv.className = isDisease ? 'result-positive' : 'result-negative';
        resultDiv.innerHTML = `
          <div class="result-title">
            ${isDisease ? '⚠️ Heart Disease Detected' : '✅ No Heart Disease Detected'}
          </div>
          <div class="probability">
            ${isDisease ? result.probability.disease : result.probability.healthy}% Probability
          </div>
          <div class="result-details">
            <p><strong>Disease Risk:</strong> ${result.probability.disease}%</p>
            <p><strong>Healthy Probability:</strong> ${result.probability.healthy}%</p>
          </div>
          <div style="margin-top: 15px; font-size: 0.9em; color: #666;">
            ${isDisease 
              ? '⚠️ Please consult a cardiologist for proper diagnosis and treatment.' 
              : '💚 Keep maintaining a healthy lifestyle with regular exercise and balanced diet.'}
          </div>
        `;
        resultDiv.style.display = 'block';
      }
    } catch (error) {
      document.getElementById('loader').style.display = 'none';
      document.getElementById('error').textContent = 'Error connecting to server: ' + error.message;
      document.getElementById('error').style.display = 'block';
    }
  });