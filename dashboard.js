document.addEventListener("DOMContentLoaded", () => {
    const ctx = document.getElementById('emotionChart').getContext('2d');
    const colors = ['#ef4444', '#8b5cf6', '#f59e0b', '#10b981', '#3b82f6', '#ec4899', '#94a3b8'];
    new Chart(ctx, {
        type: 'doughnut',
        data: { labels: chartLabels, datasets: [{ data: chartData, backgroundColor: colors, borderWidth: 0 }] },
        options: { responsive: true, plugins: { legend: { position: 'bottom', labels: { color: '#f8fafc' } } } }
    });
});