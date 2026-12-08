const GAUGE_ARC_LENGTH = 314; // approx length of the semicircle path (pi * r, r=100)

const riskColor = {
  Low: "#1F8A70",
  Moderate: "#E0A72E",
  High: "#D95F4B",
};

function setGauge(probability, riskLevel) {
  const fill = document.getElementById("gauge-fill");
  const needle = document.getElementById("gauge-needle");
  const probEl = document.getElementById("risk-prob");
  const labelEl = document.getElementById("risk-label");

  const offset = GAUGE_ARC_LENGTH * (1 - probability);
  const rotation = -90 + probability * 180;
  const color = riskColor[riskLevel] || "#1F8A70";

  fill.style.strokeDashoffset = offset;
  fill.style.stroke = color;
  needle.style.transform = `rotate(${rotation}deg)`;

  probEl.textContent = `${Math.round(probability * 100)}%`;
  probEl.style.color = color;
  labelEl.textContent = `${riskLevel} risk of no-show`;
}

async function handleSubmit(event) {
  event.preventDefault();
  const form = event.target;
  const formData = new FormData(form);

  const payload = {
    age: Number(formData.get("age")),
    gender: formData.get("gender"),
    neighbourhood: formData.get("neighbourhood"),
    waiting_days: Number(formData.get("waiting_days")),
    handicap: Number(formData.get("handicap")),
    sms_received: formData.get("sms_received") === "on",
    scholarship: formData.get("scholarship") === "on",
    hypertension: formData.get("hypertension") === "on",
    diabetes: formData.get("diabetes") === "on",
    alcoholism: formData.get("alcoholism") === "on",
  };

  const submitBtn = form.querySelector(".submit-btn");
  submitBtn.disabled = true;
  submitBtn.textContent = "Estimating…";

  try {
    const res = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const result = await res.json();
    setGauge(result.probability, result.risk_level);
  } catch (err) {
    document.getElementById("risk-label").textContent = "Prediction failed — check server logs";
  } finally {
    submitBtn.disabled = false;
    submitBtn.textContent = "Estimate risk";
  }
}

document.addEventListener("DOMContentLoaded", () => {
  document.getElementById("predict-form").addEventListener("submit", handleSubmit);
});
