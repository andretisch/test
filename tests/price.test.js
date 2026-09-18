const assert = require("node:assert/strict");
const { calcPrice, calcDelivery, formatPrice, PRODUCTS, findProduct } = require("../js/catalog.js");

assert.equal(PRODUCTS.length, 6);
assert.equal(findProduct("dachnaya").price, 89900);

const dachnaya = {
  productId: "dachnaya",
  length: 6,
  width: 2.3,
  insulation: 50,
  exterior: "vagonka",
  interior: "vagonka",
  layout: "open",
  windows: 2,
};

assert.equal(calcPrice(dachnaya), 89900);
assert.equal(calcPrice({ ...dachnaya, porch: true }), 101900);
assert.equal(calcPrice({ ...dachnaya, layout: "veranda" }), 121900);

const hozblok = {
  productId: "hozblok",
  length: 4,
  width: 2.3,
  insulation: 50,
  exterior: "vagonka",
  interior: "dvp",
  layout: "open",
  windows: 1,
};
assert.equal(calcPrice(hozblok), 64900);

assert.equal(calcDelivery(0), 0);
assert.equal(calcDelivery(40), 14000);
assert.equal(calcDelivery(80), 16600);
assert.match(formatPrice(89900), /89\s?900\s?₽/);

console.log("price tests ok");
