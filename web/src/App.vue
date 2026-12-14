<script setup>
import { onMounted, ref } from "vue";
import { api, sessionId } from "./api.js";
import AskForm from "./components/AskForm.vue";
import AnswerCard from "./components/AnswerCard.vue";
import SourceList from "./components/SourceList.vue";
import UploadPanel from "./components/UploadPanel.vue";

const health = ref(null);
const healthError = ref(false);
const busy = ref(false);
const error = ref("");
const answers = ref([]);
const sources = ref([]);

async function loadHealth() {
  try {
    health.value = await api.health();
    healthError.value = false;
  } catch {
    healthError.value = true;
  }
}

async function run(action) {
  busy.value = true;
  error.value = "";
  try {
    await action();
  } catch (e) {
    error.value = e.message;
  } finally {
    busy.value = false;
  }
}

function ask(query) {
  answers.value = [];
  // «Сравнить»: один и тот же вопрос и те же найденные документы, ответы базовой модели и модели с LoRA рядом
  const variants = query.variant === "compare" ? ["base", "lora"] : [query.variant];
  run(async () => {
    for (const variant of variants) {
      const result = await api.ask({ ...query, variant, session_id: sessionId });
      answers.value = [...answers.value, result];
      sources.value = result.sources;
    }
  });
}

function search(query) {
  answers.value = [];
  const { variant, ...body } = query;
  run(async () => {
    sources.value = (await api.search(body)).sources;
  });
}

onMounted(loadHealth);
</script>

<template>
  <header>
    <div class="brand">ChemLit RAG <span>вопросы по химической литературе</span></div>
    <div class="health">
      <template v-if="healthError">API недоступен</template>
      <template v-else-if="!health">подключение…</template>
      <template v-else-if="!health.model">модель не загружена, работает только поиск</template>
    </div>
  </header>

  <main>
    <section>
      <AskForm :busy="busy" :can-ask="!!health?.model" :has-adapter="!!health?.adapter" @ask="ask" @search="search" />
      <div class="answers" :class="{ pair: answers.length > 1 }">
        <AnswerCard v-for="item in answers" :key="item.request_id" :answer="item" />
      </div>
      <div v-if="error" class="error">{{ error }}</div>
      <SourceList :sources="sources" :cited="answers.flatMap((item) => item.citations)" />
    </section>

    <aside>
      <UploadPanel @uploaded="loadHealth" />
    </aside>
  </main>
</template>
