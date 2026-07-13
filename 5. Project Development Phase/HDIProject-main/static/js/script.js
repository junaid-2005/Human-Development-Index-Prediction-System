document.addEventListener("DOMContentLoaded", () => {

    const form = document.querySelector("form");

    if (form) {

        form.addEventListener("submit", () => {

            const button = form.querySelector("button");

            button.disabled = true;
            button.innerHTML = "Predicting...";

        });

    }

    const cards = document.querySelectorAll(".card,.form-card,.result-card");

    const observer = new IntersectionObserver((entries) => {

        entries.forEach(entry => {

            if (entry.isIntersecting) {

                entry.target.style.opacity = "1";
                entry.target.style.transform = "translateY(0px)";

            }

        });

    });

    cards.forEach(card => {

        card.style.opacity = "0";
        card.style.transform = "translateY(30px)";
        card.style.transition = "0.6s";

        observer.observe(card);

    });

});