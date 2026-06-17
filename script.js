const products = [
  {
    id: "88490495661304",
    name: "京东京造 轻量快充移动电源 10000mAh",
    imageText: "移动电源",
    listedAt: "2021-12-23",
    sales: 0,
    config: { budget: 120, targetRatio: 2.6, subsidyEnabled: true, startMode: "待起量" },
    skus: [
      { id: "100012390001", name: "白色 10000mAh 标准款 官方原装快充套装" },
      { id: "100012390002", name: "黑色 10000mAh 快充款" },
      { id: "100012390003", name: "蓝色 20000mAh 长续航款" },
    ],
  },
  {
    id: "64326062763062",
    name: "佳沃智利进口车厘子礼盒 2.5kg",
    imageText: "车厘子",
    listedAt: "2021-12-23",
    sales: 0,
    config: { budget: 100, targetRatio: 2.2, subsidyEnabled: true, startMode: "待起量" },
    skus: [
      { id: "100087650011", name: "JJ 级 2.5kg 礼盒装" },
      { id: "100087650012", name: "JJJ 级 2.5kg 礼盒装" },
    ],
  },
  {
    id: "72818490526018",
    name: "美的智能恒温电热水壶 1.7L",
    imageText: "热水壶",
    listedAt: "2022-02-18",
    sales: 12,
    config: { budget: 160, targetRatio: 3.1, subsidyEnabled: false, startMode: "已起量" },
    skus: [
      { id: "100036180018", name: "皓月白 1.7L 基础款" },
      { id: "100036180019", name: "星夜灰 1.7L 智能款" },
      { id: "100036180020", name: "薄荷绿 1.5L 便携款" },
    ],
  },
];

const expandedSpuIds = new Set([products[0].id]);
const selectedSpuIds = new Set();
const creativeSkuIds = new Set();
let activeConfigSpuId = null;
let toastTimer = null;

const COUPON_TIP =
  "针对全站智能推符合条件的在投商品，系统将向消费者随机发放不同面额的平台补贴券（平台承担补贴券费用），助力商品成单。<产品介绍＞";
const BOOST_TIP =
  "“一键起量”是一款帮助您快速获量的产品，开启后系统会花费一部分计划预算，帮助您获得更多增量，在起量周期内原投产比约束对起量任务不生效，系统将以充分获量为目标进行调优.<产品介绍＞";
const BID_TIP =
  "1、目标成交投产比：指推广计划在投放期间，所产生的总订单金额/花费。包含直接订单和间接订单（仅统计已完成、货到付款和预售，不统计取消订单和未付款订单）。\n2、最大化获量：最大化获量会在目标预算范围内最大化帮助商家提升转化，尽可能覆盖全天流量，单日预算越高获量能力越强。";

const productList = document.querySelector("#product-list");
const selectedList = document.querySelector("#selected-list");
const selectedCount = document.querySelector("#selected-count");
const clearSelectedButton = document.querySelector("#clear-selected");
const searchInput = document.querySelector("#spu-search");
const productConfirmButton = document.querySelector("#product-confirm");
const productToast = document.querySelector("#product-toast");
const toastCloseButton = document.querySelector("#toast-close");
const creativeDrawer = document.querySelector("#creative-drawer");
const creativeCloseButton = document.querySelector("#creative-close");
const creativeConfirmButton = document.querySelector("#creative-confirm");
const creativeSkuId = document.querySelector("#creative-sku-id");
const creativeProductTitle = document.querySelector("#creative-product-title");
const creativePreviewTitle = document.querySelector("#creative-preview-title");

function render() {
  const keyword = searchInput.value.trim();
  const queryIds = keyword
    .split(/[,，\s]+/)
    .map((item) => item.trim())
    .filter(Boolean);
  const filteredProducts = queryIds.length
    ? products.filter((product) => queryIds.some((query) => product.id.includes(query)))
    : products;

  productList.innerHTML = filteredProducts.map((product) => renderProduct(product)).join("");

  if (!filteredProducts.length) {
    productList.innerHTML = '<div class="empty-row">未找到匹配商品</div>';
  }

  selectedCount.textContent = selectedSpuIds.size;
  clearSelectedButton.hidden = selectedSpuIds.size === 0;
  selectedList.classList.toggle("has-config", selectedSpuIds.size > 0);
  selectedList.innerHTML = renderSelected();
}

function renderProduct(product) {
  const expanded = expandedSpuIds.has(product.id);
  const selected = selectedSpuIds.has(product.id);
  const productName = formatDisplayName(product.name);

  return `
    <article class="spu-block ${expanded ? "expanded" : ""}" data-spu-id="${product.id}">
      <div class="spu-row">
        <label class="check-wrap">
          <input class="spu-check" type="checkbox" ${selected ? "checked" : ""} aria-label="选择 ${product.name}" />
          <span></span>
        </label>
        <button class="expand-button" type="button" aria-expanded="${expanded}" aria-label="${expanded ? "折叠" : "展开"} SKU列表">
          <span aria-hidden="true">${expanded ? "⌄" : "›"}</span>
        </button>
        <div class="product-cell">
          <div class="thumb" aria-hidden="true">${product.imageText}</div>
          <div class="product-copy">
            <strong class="product-name name-tooltip" ${getNameTooltipAttrs(product.name)} aria-label="${product.name}">
              <span class="truncate-name">${productName}</span>
            </strong>
            <span>SPU ID：${product.id}</span>
          </div>
        </div>
        <time datetime="${product.listedAt}">${product.listedAt}</time>
        <span class="sales">${product.sales}</span>
      </div>
      ${expanded ? renderSkuList(product) : ""}
    </article>
  `;
}

function renderSkuList(product) {
  return `
    <div class="sku-panel">
      <div class="sku-head">
        <span>SKU名称</span>
        <span>SKU ID</span>
        <span>操作</span>
      </div>
      ${product.skus
        .map((sku) => {
          const skuName = formatDisplayName(sku.name);

          return `
            <div class="sku-row" data-sku-id="${sku.id}" data-sku-name="${sku.name}">
              <span class="sku-name name-tooltip" ${getNameTooltipAttrs(sku.name)}>
                <span class="sku-inline-thumb" aria-hidden="true">${product.imageText}</span>
                <span class="truncate-name">${skuName}</span>
              </span>
              <span class="sku-id">${sku.id}</span>
              <button class="creative-button ${creativeSkuIds.has(sku.id) ? "active" : ""}" type="button">
                编辑创意
              </button>
            </div>
          `;
        })
        .join("")}
    </div>
  `;
}

function formatDisplayName(name) {
  return name.length > 20 ? `${name.slice(0, 20)}...` : name;
}

function getNameTooltipAttrs(name) {
  if (name.length <= 20) return "";
  return `title="${escapeAttr(name)}" data-full-name="${escapeAttr(name)}"`;
}

function getTipAttrs(text) {
  return `title="${escapeAttr(text)}" data-tip="${escapeAttr(text)}"`;
}

function escapeAttr(value) {
  return value.replace(/&/g, "&amp;").replace(/"/g, "&quot;");
}

function renderSelected() {
  const selectedProducts = products.filter((product) => selectedSpuIds.has(product.id));

  if (!selectedProducts.length) {
    return "<p>暂无已选商品</p>";
  }

  const activeProduct =
    selectedProducts.find((product) => product.id === activeConfigSpuId) || selectedProducts[0];
  activeConfigSpuId = activeProduct.id;

  return `
    <div class="coupon-config">
      <span>智能补贴券</span>
      <div class="coupon-switch" role="group" aria-label="智能补贴券状态">
        <button class="${activeProduct.config.subsidyEnabled ? "active" : ""}" type="button">启动</button>
        <button class="${activeProduct.config.subsidyEnabled ? "" : "active"}" type="button">关闭</button>
      </div>
      <span class="tooltip long-tip" tabindex="0" ${getTipAttrs(COUPON_TIP)}>?</span>
    </div>
    ${selectedProducts.map((product) => renderConfigCard(product)).join("")}
  `;
}

function renderConfigCard(product) {
  return `
    <article class="config-card" data-config-spu-id="${product.id}">
      <div class="config-main">
        <div class="config-thumb" aria-hidden="true">${product.imageText}</div>
        <div class="config-summary">
          <strong class="config-name name-tooltip" ${getNameTooltipAttrs(product.name)}>
            <span class="truncate-name">${formatDisplayName(product.name)}</span>
          </strong>
          <span>SPU ID： ${product.id} <b aria-label="配置提醒">!</b></span>
        </div>
      </div>
      <div class="config-metrics">
        <span>统一预算（￥）： <strong>${product.config.budget}</strong> <button type="button" aria-label="编辑预算">✎</button> <em>券</em></span>
        <span>出价方式 <span class="help-dot" tabindex="0" ${getTipAttrs(BID_TIP)}>?</span></span>
        <span>目标成交投产比： <strong>${product.config.targetRatio}</strong> <button type="button" aria-label="编辑目标成交投产比">✎</button></span>
      </div>
      <div class="launch-row">
        <span>一键起量 <span class="help-dot" tabindex="0" ${getTipAttrs(BOOST_TIP)}>?</span></span>
        <button class="toggle" type="button" aria-label="一键起量开关"><span></span></button>
        <strong>${product.config.startMode}</strong>
      </div>
    </article>
  `;
}

productList.addEventListener("click", (event) => {
  const spuBlock = event.target.closest(".spu-block");
  if (!spuBlock) return;

  const spuId = spuBlock.dataset.spuId;

  if (event.target.closest(".expand-button")) {
    if (expandedSpuIds.has(spuId)) {
      expandedSpuIds.delete(spuId);
    } else {
      expandedSpuIds.add(spuId);
    }
    render();
    return;
  }

  const checkbox = event.target.closest(".spu-check");
  if (checkbox) {
    if (checkbox.checked) {
      selectedSpuIds.add(spuId);
      activeConfigSpuId = spuId;
    } else {
      selectedSpuIds.delete(spuId);
      if (activeConfigSpuId === spuId) {
        activeConfigSpuId = selectedSpuIds.values().next().value || null;
      }
    }
    render();
    return;
  }

  const creativeButton = event.target.closest(".creative-button");
  if (creativeButton) {
    const skuRow = creativeButton.closest(".sku-row");
    const spuBlockForSku = creativeButton.closest(".spu-block");
    const product = products.find((item) => item.id === spuBlockForSku.dataset.spuId);
    const skuId = skuRow.dataset.skuId;
    const skuName = skuRow.dataset.skuName;

    creativeSkuIds.add(skuId);
    openCreativeDrawer({ skuId, skuName, product });
    render();
    return;
  }

  if (event.target.closest(".sku-panel")) return;

  selectedSpuIds.add(spuId);
  activeConfigSpuId = spuId;
  render();
});

searchInput.addEventListener("input", render);

productConfirmButton.addEventListener("click", () => {
  if (selectedSpuIds.size === 0) {
    showProductToast();
  }
});

toastCloseButton.addEventListener("click", hideProductToast);

clearSelectedButton.addEventListener("click", () => {
  selectedSpuIds.clear();
  activeConfigSpuId = null;
  render();
});

creativeCloseButton.addEventListener("click", closeCreativeDrawer);
creativeConfirmButton.addEventListener("click", closeCreativeDrawer);

function openCreativeDrawer({ skuId, skuName, product }) {
  const title = `${product?.name || "西门子（SIEMENS）冰立方500L十字门冰箱"} ${skuName}`;

  creativeSkuId.textContent = skuId;
  creativeProductTitle.value = title;
  creativePreviewTitle.textContent = `${title} 【价保618】大容量超薄微平嵌 抑菌清新 一级能效 KC88CE163C 国家补贴`;
  creativeDrawer.hidden = false;
  document.body.classList.add("creative-open");
}

function closeCreativeDrawer() {
  creativeDrawer.hidden = true;
  document.body.classList.remove("creative-open");
}

function showProductToast() {
  productToast.hidden = false;
  productToast.classList.remove("leaving");

  if (toastTimer) clearTimeout(toastTimer);
  toastTimer = setTimeout(hideProductToast, 3200);
}

function hideProductToast() {
  if (productToast.hidden) return;

  productToast.classList.add("leaving");
  if (toastTimer) clearTimeout(toastTimer);
  toastTimer = setTimeout(() => {
    productToast.hidden = true;
    productToast.classList.remove("leaving");
    toastTimer = null;
  }, 180);
}

render();
