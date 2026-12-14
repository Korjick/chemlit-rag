<script setup>
import { onMounted, ref } from "vue";
import { api } from "../api.js";

const emit = defineEmits(["uploaded"]);
const file = ref(null);
const busy = ref(false);
const status = ref("");
const documents = ref([]);

async function load() {
  documents.value = await api.documents().catch(() => []);
}

async function upload() {
  if (!file.value) return;
  busy.value = true;
  status.value = `Разбираю ${file.value.name}…`;
  try {
    const result = await api.upload(file.value);
    status.value = result.duplicate
      ? `${result.filename} уже загружен`
      : `${result.filename}: ${result.pages} стр., ${result.chunks} фрагментов, разбор ${result.parse_seconds} с`;
    await load();
    emit("uploaded");
  } catch (e) {
    status.value = `Ошибка: ${e.message}`;
  } finally {
    busy.value = false;
  }
}

async function remove(document) {
  busy.value = true;
  try {
    await api.deleteDocument(document.document_id);
    status.value = `${document.filename} удалён`;
    await load();
    emit("uploaded");
  } catch (e) {
    status.value = `Ошибка: ${e.message}`;
  } finally {
    busy.value = false;
  }
}

onMounted(load);
</script>

<template>
  <section class="panel">
    <h2>Свои документы</h2>
    <form @submit.prevent="upload">
      <input type="file" accept="application/pdf" required @change="file = $event.target.files[0]">
      <button type="submit" :disabled="busy || !file">{{ busy ? "Загрузка…" : "Загрузить PDF" }}</button>
    </form>
    <p class="hint">PDF разбирается на CPU (LiteParse + OCRia-nano), режется на фрагменты и сразу участвует в поиске.</p>
    <p v-if="status" class="hint">{{ status }}</p>
    <ul class="documents">
      <li v-for="d in documents" :key="d.document_id">
        <div>{{ d.filename }} <span>· {{ d.pages }} стр. · {{ d.chunks }} фрагм.</span></div>
        <button type="button" class="secondary remove" :disabled="busy" :title="`Удалить ${d.filename}`"
                @click="remove(d)">Удалить</button>
      </li>
    </ul>
  </section>
</template>
