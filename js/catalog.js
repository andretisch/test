(function (global) {
  const PRODUCTS = [
    {
      id: "hozblok",
      name: "Хозблок",
      size: "4 × 2,3 м",
      length: 4,
      width: 2.3,
      price: 64900,
      tag: "инвентарь",
      layout: "open",
      windows: 1,
      insulation: 50,
      exterior: "vagonka",
      interior: "dvp",
      image: "assets/cabin-hozblok.svg",
      leadTime: "1–2 дня",
      area: "9,2 м²",
      summary: "Компактный сарай для инструментов, насоса и зимних покрышек. Ставится за час.",
      features: ["1 окно 80×80", "дверь 80×190", "утепление 50 мм", "лыжи 100×100"],
    },
    {
      id: "dachnaya",
      name: "Дачная",
      size: "6 × 2,3 м",
      length: 6,
      width: 2.3,
      price: 89900,
      tag: "хит",
      layout: "open",
      windows: 2,
      insulation: 50,
      exterior: "vagonka",
      interior: "vagonka",
      image: "assets/cabin-dachnaya.svg",
      leadTime: "2–3 дня",
      area: "13,8 м²",
      summary: "Классика участка: переночевать, хранить урожай, переждать дождь. Два окна, вагонка внутри.",
      features: ["2 окна", "вагонка внутри", "потолок 2,0 м", "пол OSB 18 мм"],
    },
    {
      id: "veranda",
      name: "С верандой",
      size: "6 × 2,3 м",
      length: 6,
      width: 2.3,
      price: 118900,
      tag: "лето",
      layout: "veranda",
      windows: 2,
      insulation: 50,
      exterior: "vagonka",
      interior: "vagonka",
      image: "assets/cabin-veranda.svg",
      leadTime: "3–4 дня",
      area: "13,8 м² + веранда",
      summary: "Жилая комната и открытая веранда под одним скатом. Утром чай, вечером садовый инвентарь не мешает.",
      features: ["веранда 1,5 м", "2 окна", "утепление 50 мм", "ступеньки в комплекте"],
    },
    {
      id: "sanuzel",
      name: "С санузлом",
      size: "7 × 2,4 м",
      length: 7,
      width: 2.4,
      price: 154900,
      tag: "житьё",
      layout: "bath",
      windows: 3,
      insulation: 100,
      exterior: "brus",
      interior: "vagonka",
      image: "assets/cabin-bath.svg",
      leadTime: "5–7 дней",
      area: "16,8 м²",
      summary: "Комната, тамбур и мокрый угол под душ с биотуалетом. Утепление 100 мм — весна и осень без обогревателя.",
      features: ["санузел + тамбур", "3 окна ПВХ", "утепление 100 мм", "имитация бруса"],
    },
    {
      id: "dvuhkomnatnaya",
      name: "Две комнаты",
      size: "6 × 3,0 м",
      length: 6,
      width: 3,
      price: 178900,
      tag: "семья",
      layout: "rooms",
      windows: 3,
      insulation: 100,
      exterior: "brus",
      interior: "vagonka",
      image: "assets/cabin-rooms.svg",
      leadTime: "5–7 дней",
      area: "18,0 м²",
      summary: "Шире обычной бытовки: спальня и гостиная, можно поставить два топчана и стол. Потолок 2,2 м.",
      features: ["перегородка с дверью", "3 окна", "ширина 3 м", "потолок 2,2 м"],
    },
    {
      id: "metall",
      name: "Блок-контейнер",
      size: "6 × 2,4 м",
      length: 6,
      width: 2.4,
      price: 164900,
      tag: "металл",
      layout: "open",
      windows: 2,
      insulation: 100,
      exterior: "proflist",
      interior: "osb",
      image: "assets/cabin-metal.svg",
      leadTime: "в наличии",
      area: "14,4 м²",
      summary: "Каркас из швеллера, профлист, не боится снега и соседских коз. Для круглогодичной мастерской.",
      features: ["каркас металл", "профлист снаружи", "минвата 100 мм", "окно ПВХ 2 шт."],
    },
  ];

  const EXTERIOR_PRICE = { vagonka: 0, brus: 14000, proflist: -6000 };
  const INTERIOR_PRICE = { dvp: 0, osb: 4500, vagonka: 16000 };
  const LAYOUT_PRICE = { open: 0, rooms: 18000, veranda: 32000, bath: 48000 };

  function roundHundred(value) {
    return Math.round(value / 100) * 100;
  }

  function calcPrice(config) {
    const product = findProduct(config.productId) || PRODUCTS.find((item) => item.id === "dachnaya");
    const length = Number(config.length);
    const width = Number(config.width);
    const insulation = Number(config.insulation);
    const windows = Math.max(1, Number(config.windows) || 1);
    const area = length * width;
    const baseArea = product.length * product.width;

    let price = product.price;
    price += (area - baseArea) * 5200;
    price += ((insulation - product.insulation) / 50) * area * 1100;
    price += (EXTERIOR_PRICE[config.exterior] || 0) - (EXTERIOR_PRICE[product.exterior] || 0);
    price += (INTERIOR_PRICE[config.interior] || 0) - (INTERIOR_PRICE[product.interior] || 0);
    price += (LAYOUT_PRICE[config.layout] || 0) - (LAYOUT_PRICE[product.layout] || 0);
    price += (windows - product.windows) * 6500;

    if (config.pvc) price += windows * 3500;
    if (config.electricity) price += 18500;
    if (config.porch) price += 12000;

    return Math.max(roundHundred(price), 49900);
  }

  function calcDelivery(km) {
    const distance = Number(km);
    if (!Number.isFinite(distance) || distance <= 0) return 0;
    if (distance <= 60) return 14000;
    return 14000 + Math.round((distance - 60) * 130);
  }

  function formatPrice(value) {
    return new Intl.NumberFormat("ru-RU").format(value) + " ₽";
  }

  function findProduct(id) {
    return PRODUCTS.find((item) => item.id === id) || null;
  }

  const api = {
    PRODUCTS,
    calcPrice,
    calcDelivery,
    formatPrice,
    findProduct,
  };

  if (typeof module !== "undefined" && module.exports) {
    module.exports = api;
  } else {
    global.Polesie = api;
  }
})(typeof window !== "undefined" ? window : global);
