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

function displayResultOnMap(baseFile, damageUrl, floodUrl, fireUrl, alignedResolution = null) {
    if (imageOverlay) map.removeLayer(imageOverlay);
    if (layers.damage) map.removeLayer(layers.damage);
    if (layers.flood) map.removeLayer(layers.flood);
    if (layers.fire) map.removeLayer(layers.fire);

    // Fall back to post_image whenever pre_image is omitted
    const postInput = document.getElementById('post-img');
    const effectiveBaseFile = baseFile || (postInput && postInput.files ? postInput.files[0] : null);
    if (!effectiveBaseFile) return;

    const baseUrl = URL.createObjectURL(effectiveBaseFile);
    const img = new Image();

    img.onload = function () {
        const targetWidth = Array.isArray(alignedResolution) && alignedResolution.length === 2
            ? alignedResolution[0]
            : img.width;
        const targetHeight = Array.isArray(alignedResolution) && alignedResolution.length === 2
            ? alignedResolution[1]
            : img.height;
        const bounds = [[0, 0], [targetHeight, targetWidth]];

        imageOverlay = L.imageOverlay(baseUrl, bounds).addTo(map);
        
        layers.damage = L.imageOverlay(damageUrl, bounds, { interactive: false }).addTo(map);
        layers.flood = L.imageOverlay(floodUrl, bounds, { interactive: false }).addTo(map);
        layers.fire = L.imageOverlay(fireUrl, bounds, { interactive: false }).addTo(map);

        map.fitBounds(bounds);
        
        // Ensure UI toggles match the newly loaded map layers
        toggleLayer('damage');
        toggleLayer('flood');
        toggleLayer('fire');
    };
    img.src = baseUrl;
}

function toggleLayer(layerId) {
    const toggleEl = document.getElementById(`toggle-${layerId}`);
    if (!toggleEl) return;
    const isChecked = toggleEl.checked;
    if (layers[layerId]) {
        if (isChecked) {
            map.addLayer(layers[layerId]);
        } else {
            map.removeLayer(layers[layerId]);
        }
    }
}
