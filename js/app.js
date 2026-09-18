(function () {
  const { PRODUCTS, calcPrice, calcDelivery, formatPrice, findProduct } = window.Polesie;

  const catalogEl = document.getElementById("catalog-grid");
  const filterEl = document.getElementById("filters");
  const planEl = document.getElementById("plan");
  const priceEl = document.getElementById("build-price");
  const deliveryEl = document.getElementById("delivery-price");
  const totalEl = document.getElementById("total-price");
  const specEl = document.getElementById("build-spec");
  const form = document.getElementById("order-form");
  const success = document.getElementById("order-success");
  const menuToggle = document.getElementById("menu-toggle");
  const nav = document.getElementById("site-nav");

  const state = {
    filter: "all",
    length: 6,
    width: 2.3,
    insulation: 50,
    exterior: "vagonka",
    interior: "vagonka",
    layout: "open",
    windows: 2,
    pvc: false,
    electricity: false,
    porch: false,
    km: 40,
    selectedProduct: "dachnaya",
  };

  function productMatches(product, filter) {
    if (filter === "all") return true;
    if (filter === "wood") return product.exterior !== "proflist";
    if (filter === "live") return product.layout !== "open" || product.id === "dachnaya";
    if (filter === "storage") return product.id === "hozblok" || product.id === "metall";
    return product.tag === filter;
  }

  function renderCatalog() {
    const items = PRODUCTS.filter((item) => productMatches(item, state.filter));
    catalogEl.innerHTML = items
      .map(
        (item) => `
        <article class="card" data-id="${item.id}">
          <img src="${item.image}" alt="${item.name} ${item.size}">
          <div class="card-body">
            <span class="tag">${item.tag}</span>
            <h3>${item.name}</h3>
            <p class="muted">${item.size} · ${item.area} · ${item.leadTime}</p>
            <p>${item.summary}</p>
            <ul class="feature-list">
              ${item.features.map((feature) => `<li>${feature}</li>`).join("")}
            </ul>
            <strong class="price">от ${formatPrice(item.price)}</strong>
            <button class="btn btn-ghost" type="button" data-assemble="${item.id}">Собрать эту</button>
          </div>
        </article>`
      )
      .join("");
  }

  function currentConfig() {
    return {
      productId: state.selectedProduct,
      length: Number(document.getElementById("length").value),
      width: Number(document.getElementById("width").value),
      insulation: Number(document.getElementById("insulation").value),
      exterior: document.getElementById("exterior").value,
      interior: document.getElementById("interior").value,
      layout: document.getElementById("layout").value,
      windows: Number(document.getElementById("windows").value),
      pvc: document.getElementById("pvc").checked,
      electricity: document.getElementById("electricity").checked,
      porch: document.getElementById("porch").checked,
      km: Number(document.getElementById("km").value || 0),
    };
  }

  function layoutLabel(layout) {
    return {
      open: "одна комната",
      rooms: "две комнаты",
      veranda: "с верандой",
      bath: "с санузлом",
    }[layout];
  }

  function renderPlan(config) {
    const scale = 42;
    const pad = 36;
    const bodyW = config.length * scale;
    const bodyH = config.width * scale;
    const veranda = config.layout === "veranda";
    const extra = veranda ? 1.4 * scale : 0;
    const svgW = bodyW + extra + pad * 2;
    const svgH = bodyH + pad * 2;
    const x = pad;
    const y = pad;
    const doorW = 18;
    const winW = 22;

    let extras = "";
    if (config.layout === "rooms") {
      extras += `<line x1="${x + bodyW / 2}" y1="${y}" x2="${x + bodyW / 2}" y2="${y + bodyH}" stroke="#3c2a1e" stroke-dasharray="6 5"/>`;
    }
    if (config.layout === "bath") {
      extras += `<rect x="${x + bodyW - bodyW * 0.28}" y="${y}" width="${bodyW * 0.28}" height="${bodyH * 0.55}" fill="none" stroke="#3c2a1e"/>
        <text x="${x + bodyW - bodyW * 0.14}" y="${y + 22}" text-anchor="middle" font-size="11" fill="#6b5e4e">с/у</text>`;
    }
    if (veranda) {
      extras += `<rect x="${x + bodyW}" y="${y}" width="${extra}" height="${bodyH}" fill="none" stroke="#3c2a1e"/>
        <text x="${x + bodyW + extra / 2}" y="${y + bodyH / 2}" text-anchor="middle" font-size="12" fill="#6b5e4e">веранда</text>`;
    }

    const windows = Array.from({ length: config.windows }, (_, index) => {
      const wx = x + 40 + index * ((bodyW - 80) / Math.max(config.windows, 1));
      return `<rect x="${wx}" y="${y - 3}" width="${winW}" height="6" fill="#7aa0c4"/>`;
    }).join("");

    planEl.innerHTML = `
      <svg viewBox="0 0 ${svgW} ${svgH}" role="img" aria-label="План бытовки ${config.length} на ${config.width} метра">
        <rect x="${x}" y="${y}" width="${bodyW}" height="${bodyH}" fill="#fbf7f0" stroke="#3c2a1e" stroke-width="3"/>
        <rect x="${x + 28}" y="${y + bodyH - 3}" width="${doorW}" height="8" fill="#c47a3a"/>
        ${windows}
        ${extras}
        <text x="${x + bodyW / 2}" y="${y + bodyH + 22}" text-anchor="middle" font-size="12" fill="#6b5e4e">${config.length} × ${config.width} м</text>
      </svg>`;
  }

  function renderSummary() {
    const config = currentConfig();
    const price = calcPrice(config);
    const delivery = calcDelivery(config.km);
    priceEl.textContent = formatPrice(price);
    deliveryEl.textContent = config.km > 0 ? formatPrice(delivery) : "самовывоз";
    totalEl.textContent = formatPrice(price + delivery);
    specEl.textContent = `${config.length}×${config.width} м, ${config.insulation} мм, ${layoutLabel(config.layout)}, окон ${config.windows}`;
    renderPlan(config);
    document.getElementById("order-config").value = `${specEl.textContent}; ${formatPrice(price)}`;
  }

  function applyProduct(id, options) {
    const product = findProduct(id);
    if (!product) return;
    state.selectedProduct = id;
    document.getElementById("length").value = String(product.length);
    document.getElementById("width").value = String(product.width);
    document.getElementById("insulation").value = String(product.insulation);
    document.getElementById("exterior").value = product.exterior;
    document.getElementById("interior").value = product.interior;
    document.getElementById("layout").value = product.layout;
    document.getElementById("windows").value = String(product.windows);
    document.getElementById("model").value = product.id;
    renderSummary();
    if (options && options.scroll) {
      document.getElementById("builder").scrollIntoView({ behavior: "smooth" });
    }
  }

  filterEl.addEventListener("click", (event) => {
    const button = event.target.closest("[data-filter]");
    if (!button) return;
    state.filter = button.dataset.filter;
    filterEl.querySelectorAll("[data-filter]").forEach((el) => {
      el.classList.toggle("is-active", el === button);
      el.setAttribute("aria-pressed", el === button ? "true" : "false");
    });
    renderCatalog();
  });

  catalogEl.addEventListener("click", (event) => {
    const button = event.target.closest("[data-assemble]");
    if (!button) return;
    applyProduct(button.dataset.assemble, { scroll: true });
  });

  document.getElementById("builder-form").addEventListener("input", renderSummary);

  menuToggle.addEventListener("click", () => {
    const open = nav.classList.toggle("is-open");
    menuToggle.setAttribute("aria-expanded", open ? "true" : "false");
  });

  nav.addEventListener("click", (event) => {
    if (event.target.tagName === "A") nav.classList.remove("is-open");
  });

  document.getElementById("model").addEventListener("change", (event) => {
    applyProduct(event.target.value, { scroll: false });
  });

  form.addEventListener("submit", (event) => {
    event.preventDefault();
    const name = form.name.value.trim();
    const phone = form.phone.value.trim();
    const error = document.getElementById("form-error");
    if (name.length < 2) {
      error.textContent = "Напишите имя, чтобы мы знали, как к вам обратиться.";
      form.name.focus();
      return;
    }
    if (!/^\+?[0-9()\-\s]{10,}$/.test(phone)) {
      error.textContent = "Телефон нужен в формате +7 900 000-00-00.";
      form.phone.focus();
      return;
    }
    error.textContent = "";
    const order = {
      createdAt: new Date().toISOString(),
      name,
      phone,
      place: form.place.value.trim(),
      config: form.config.value,
      comment: form.comment.value.trim(),
    };
    const stored = JSON.parse(localStorage.getItem("polesie-orders") || "[]");
    stored.push(order);
    localStorage.setItem("polesie-orders", JSON.stringify(stored));
    success.classList.add("is-visible");
    success.innerHTML = `<strong>Заявку сохранили на этом устройстве.</strong><p>Перезвоним ${name}: ${phone}. Комплектация: ${order.config}</p>`;
    form.reset();
    document.getElementById("model").value = state.selectedProduct;
    renderSummary();
  });

  renderCatalog();
  applyProduct("dachnaya", { scroll: false });
})();
