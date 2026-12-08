(() => {
    const canvas = document.querySelector("#terrain");
    const context = canvas.getContext("2d");
    const date = document.querySelector("#epoch");
    const rotation = document.querySelector("#rotation");
    const epochs = window.surveyEpochs;
    const bounds = [[Infinity, -Infinity], [Infinity, -Infinity], [Infinity, -Infinity]];
    for (const epoch of Object.values(epochs)) {
        for (const point of epoch.points) {
            point.forEach((value, axis) => {
                bounds[axis][0] = Math.min(bounds[axis][0], value);
                bounds[axis][1] = Math.max(bounds[axis][1], value);
            });
        }
    }
    const centre = bounds.map(([lo, hi]) => (lo + hi) / 2);
    const scale = Math.min(canvas.width, canvas.height) * 0.88 /
        Math.hypot(...bounds.map(([lo, hi]) => hi - lo));
    const tilt = Math.PI / 4;

    function render() {
        const {points, faces} = epochs[date.value];
        const theta = Number(rotation.value) * Math.PI / 180;
        const sin = Math.sin(theta), cos = Math.cos(theta);
        const screen = points.map(([x, y, z]) => {
            x -= centre[0];
            y -= centre[1];
            const horizontal = x * cos - y * sin;
            const depth = x * sin + y * cos;
            const height = z - centre[2];
            return [canvas.width / 2 + horizontal * scale,
                    canvas.height / 2 - (height * Math.cos(tilt) + depth * Math.sin(tilt)) * scale,
                    depth * Math.cos(tilt) - height * Math.sin(tilt), z];
        });
        const triangles = faces.map(indices => {
            const vertices = indices.map(index => screen[index]);
            return {vertices, depth: vertices.reduce((total, point) => total + point[2], 0)};
        }).sort((a, b) => b.depth - a.depth);
        context.clearRect(0, 0, canvas.width, canvas.height);
        for (const {vertices} of triangles) {
            const height = vertices.reduce((total, point) => total + point[3], 0) / 3;
            const level = (height - bounds[2][0]) / (bounds[2][1] - bounds[2][0] || 1);
            context.fillStyle = `hsl(${195 - 155 * level} 44% ${29 + 43 * level}%)`;
            context.beginPath();
            vertices.forEach(([x, y], index) => index ? context.lineTo(x, y) : context.moveTo(x, y));
            context.closePath();
            context.fill();
            context.strokeStyle = context.fillStyle;
            context.lineWidth = 0.6;
            context.stroke();
        }
    }

    date.addEventListener("change", render);
    rotation.addEventListener("input", render);
    render();
})();
