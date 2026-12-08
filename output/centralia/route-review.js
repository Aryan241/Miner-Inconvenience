(() => {
    const {width, height, routes, layerId, reviewOrder, imagePath} = window.centraliaReview;
    const orderSelect = document.querySelector("#review-order");
    const routeSelect = document.querySelector("#review-route");
    const decisionSelect = document.querySelector("#review-decision");
    const canvas = document.querySelector("#review-map");
    const progress = document.querySelector("#review-progress");
    const context = canvas.getContext("2d");
    const importInput = document.querySelector("#review-import");
    const importStatus = document.querySelector("#review-import-status");
    const allowed = new Set(["unreviewed", "visible_road", "needs_correction", "unclear"]);
    const csvHeader = "layer_id,length_rank,length_m,photo_review";
    const routeLengths = new Map(routes.map(route => [String(route.rank), String(route.length)]));
    const routesByRank = new Map(routes.map(route => [String(route.rank), route]));
    const decisions = new Map();
    const photo = new Image();
    canvas.width = width;
    canvas.height = height;

    function drawLine(route, color, lineWidth) {
        context.beginPath();
        route.points.forEach(([x, y], index) => {
            if (index === 0) context.moveTo(x, y);
            else context.lineTo(x, y);
        });
        context.strokeStyle = color;
        context.lineWidth = lineWidth;
        context.stroke();
    }

    function render() {
        const selected = routesByRank.get(routeSelect.value);
        decisionSelect.value = decisions.get(selected.rank) || "";
        progress.textContent = `Route ${selected.rank} · ${selected.length.toFixed(1)} m · ${decisions.size} of ${routes.length} reviewed`;
        if (!photo.complete || !photo.naturalWidth) return;
        context.drawImage(photo, 0, 0, width, height);
        routes.forEach(route => drawLine(route, route.method === "dark_contrast"
            ? "#ab35df" : "#49cfe69c", 2));
        drawLine(selected, "#19262c", 7);
        drawLine(selected, "#ffe050", 4);
    }

    function setRouteOptions() {
        const selected = routeSelect.value;
        const orderedRoutes = orderSelect.value === "coverage"
            ? reviewOrder.map(rank => routesByRank.get(String(rank)))
            : routes;
        routeSelect.replaceChildren(...orderedRoutes.map(route => new Option(
            `Route ${route.rank} · ${route.length.toFixed(1)} m${route.method === "dark_contrast" ? " · Contrast retry" : ""}`, route.rank
        )));
        if (routesByRank.has(selected)) routeSelect.value = selected;
        render();
    }

    orderSelect.addEventListener("change", setRouteOptions);
    routeSelect.addEventListener("change", render);
    decisionSelect.addEventListener("change", () => {
        const rank = routesByRank.get(routeSelect.value).rank;
        if (decisionSelect.value) decisions.set(rank, decisionSelect.value);
        else decisions.delete(rank);
        render();
    });
    importInput.addEventListener("change", async () => {
        const file = importInput.files[0];
        importInput.value = "";
        if (!file) return;
        try {
            const lines = (await file.text()).trim().split(/\r?\n/);
            if (lines.shift() !== csvHeader || lines.length !== routes.length) {
                throw new Error("Use a decisions CSV exported by this review map.");
            }
            const loaded = new Map();
            for (const line of lines) {
                const fields = line.split(",");
                const [id, rank, length, decision] = fields;
                if (id !== layerId) throw new Error("This CSV belongs to a different route layer.");
                if (fields.length !== 4 || routeLengths.get(rank) !== length
                    || loaded.has(rank) || !allowed.has(decision)) {
                    throw new Error("The CSV contains an invalid or duplicate route decision.");
                }
                loaded.set(rank, decision);
            }
            decisions.clear();
            for (const [rank, decision] of loaded) {
                if (decision !== "unreviewed") decisions.set(Number(rank), decision);
            }
            importStatus.textContent = `Loaded ${decisions.size} saved decisions.`;
            render();
        } catch (error) {
            importStatus.textContent = error.message;
        }
    });
    document.querySelector("#review-download").addEventListener("click", () => {
        const rows = routes.map(route =>
            `${layerId},${route.rank},${route.length},${decisions.get(route.rank) || "unreviewed"}`);
        const file = new Blob([[csvHeader, ...rows].join("\r\n") + "\r\n"],
                              {type: "text/csv"});
        const link = document.createElement("a");
        link.href = URL.createObjectURL(file);
        link.download = "centralia-route-review.csv";
        link.click();
        setTimeout(() => URL.revokeObjectURL(link.href), 1000);
    });
    photo.addEventListener("load", render);
    photo.src = imagePath || "review_aerial.png";
    setRouteOptions();
})();
