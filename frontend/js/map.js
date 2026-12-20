const map = L.map('map', {
    crs: L.CRS.Simple,
    minZoom: -2,
    maxZoom: 2
});

let imageOverlay = null;
let layers = {
    damage: null,
    flood: null,
    fire: null
};

function displayResultOnMap(baseFile, damageUrl, floodUrl, fireUrl) {
    if (imageOverlay) map.removeLayer(imageOverlay);
    if (layers.damage) map.removeLayer(layers.damage);
    if (layers.flood) map.removeLayer(layers.flood);
    if (layers.fire) map.removeLayer(layers.fire);

    const baseUrl = URL.createObjectURL(baseFile);
    const img = new Image();

    img.onload = function () {
        const bounds = [[0, 0], [img.height, img.width]];

        imageOverlay = L.imageOverlay(baseUrl, bounds).addTo(map);
        
        layers.damage = L.imageOverlay(damageUrl, bounds, { interactive: false }).addTo(map);
        layers.flood = L.imageOverlay(floodUrl, bounds, { interactive: false }).addTo(map);
        layers.fire = L.imageOverlay(fireUrl, bounds, { interactive: false }).addTo(map);

        map.fitBounds(bounds);
        
        // Ensure UI toggles match the newly loaded map layers
        toggleLayer('damage');
        toggleLayer('flood');
        toggleLayer('fire');
    }
    img.src = baseUrl;
}

function toggleLayer(layerId) {
    const isChecked = document.getElementById(`toggle-${layerId}`).checked;
    if (layers[layerId]) {
        if (isChecked) {
            map.addLayer(layers[layerId]);
        } else {
            map.removeLayer(layers[layerId]);
        }
    }
}